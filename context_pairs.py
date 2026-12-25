"""Plan paired sign views, or render them from matching local frames."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

from inspect_sign import read


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def intersection(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h


def in_corner(b, w, h):
    """The four reserved corners each occupy 20% of width by 12% of height."""
    return (5*b[0] < w or 5*b[2] > 4*w) and (25*b[1] < 3*h or 25*b[3] > 22*h)


def geometry(row, others):
    w, h = row['frame_width'], row['frame_height']
    b = list(map(int, row['bbox_xyxy']))
    l, t, r, d = b
    span = max(r-l, d-t)
    scale, reason, box = 1.0, 'edge', b
    for factor in (2.0, 1.5):
        pad = round(span * (factor - 1) / 2)
        candidate = [l-pad, t-pad, r+pad, d+pad]
        if not pad or min(candidate[:2]) < 0 or candidate[2] > w or candidate[3] > h:
            reason = 'edge' if pad else 'no_padding'
        elif in_corner(candidate, w, h):
            reason = 'corner'
        else:
            scale, reason, box = factor, 'expanded', candidate
            break
    neighbors = 0
    for other in others:
        q = list(map(int, other['bbox_xyxy']))
        if 2 * intersection(q, b) < area(q) <= 2 * intersection(q, box):
            neighbors += 1
    return dict(crop_id=row['crop_id'], observation_id=row['observation_id'],
                source_id=row['source_id'], time_sec=row['time_sec'], split=row['split'],
                scale=scale, status=reason, tight_corner=in_corner(b, w, h),
                view_xyxy=box, target_xyxy=[l-box[0], t-box[1], r-box[0], d-box[1]],
                added_neighbors=neighbors)


def plan(rows):
    """Use the release representative, but count all accepted same-frame boxes."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row['source_id'], row['time_sec'])].append(row)
    reps = sorted((r for r in rows if r['observation_id'] == r['representative_observation_id']),
                  key=lambda r: r['crop_id'])
    return [geometry(r, groups[(r['source_id'], r['time_sec'])]) for r in reps]


def jsonl(rows):
    return ''.join(json.dumps(r, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
                   + '\n' for r in rows)


def checked_name(value):
    if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_-]*', value):
        raise ValueError('Use simple alphanumeric IDs with underscores or hyphens')
    return value


def under(directory, name):
    root = directory.resolve()
    path = (root / name).resolve()
    if root not in path.parents or Path(name).is_absolute():
        raise ValueError('Expected a relative path inside the input directory')
    return path


def inputs(directory, rows, export=None, frame=None):
    """Resolve only explicitly supplied local files. Check provenance for batch input."""
    if frame is not None:
        if len(rows) != 1 or export is not None:
            raise ValueError('A single frame needs exactly one selected observation')
        return {rows[0]['observation_id']: (frame, None)}
    if export is None:
        if not all(r['crop_id'].startswith('synth_crop_') for r in rows):
            raise ValueError('Supply a local --frame or --export')
        return {r['observation_id']: (under(directory, 'frames/'+checked_name(r['source_id'])+'.png'), None)
                for r in rows}
    wanted = {r['observation_id']: r for r in rows}
    paths = {}
    with (export / 'manifest.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            item = json.loads(line)
            key = item['proposal_id']
            if key not in wanted:
                continue
            obs = wanted[key]
            if (key in paths or obs['crop_id'] != item['image_sha256'] or
                    any(obs[k] != item[k] for k in ('source_id', 'time_sec', 'bbox_xyxy',
                                                   'frame_width', 'frame_height'))):
                raise ValueError('Manifest mismatch for '+key)
            paths[key] = under(export, item['frame_image']), item['frame_image_sha256']
    if set(paths) != set(wanted):
        raise ValueError('Missing frame reference in export')
    return paths


def write_new(path, data):
    with path.open('xb') as stream:
        stream.write(data)


def png(image):
    out = BytesIO()
    image.save(out, format='PNG', optimize=False)
    return out.getvalue()


def render_group(task):
    from PIL import Image
    (path, expected, synthetic), jobs, out = task
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if expected is not None and expected != digest:
        raise ValueError('Source frame digest mismatch')
    if synthetic:
        with Image.open(BytesIO(raw)) as source:
            image = source.convert('RGB')
    else:
        import cv2
        import numpy as np
        mat = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if mat is None:
            raise ValueError('Cannot decode local frame')
        image = Image.fromarray(cv2.cvtColor(mat, cv2.COLOR_BGR2RGB))
    finished = []
    for row, view in jobs:
        key = checked_name(view['observation_id'])
        if image.size != (row['frame_width'], row['frame_height']):
            raise ValueError('Wrong frame dimensions for '+key)
        x, y, right, bottom = map(int, row['bbox_xyxy'])
        if synthetic:
            tight = png(image.crop((x, y, right, bottom)))
        else:
            ok, blob = cv2.imencode('.jpg', mat[y:bottom, x:right])
            if not ok:
                raise ValueError('JPEG encoding failed')
            tight = blob.tobytes()
        if sha256(tight).hexdigest() != row['crop_id'].removeprefix('synth_crop_'):
            raise ValueError('Tight digest mismatch for '+key+' (check frame, stream and encoder)')
        small = 'tight/'+key+('.png' if synthetic else '.jpg')
        write_new(out / small, tight)
        wide = wide_digest = None
        if view['status'] == 'expanded':
            wide = 'context/'+key+'.png'
            # Keep all decoded frame pixels, without a second lossy encoding.
            data = png(image.crop(view['view_xyxy']))
            wide_digest = sha256(data).hexdigest()
            write_new(out / wide, data)
        finished.append(dict(view, tight_file=small, context_file=wide,
                             context_sha256=wide_digest, frame_sha256=digest))
    return finished


def viewer(entries):
    template = Path(__file__).with_name('pair_viewer.html').read_text(encoding='utf-8')
    fields = ('observation_id', 'source_id', 'time_sec', 'scale', 'status', 'split', 'tight_file',
              'context_file', 'target_xyxy', 'view_xyxy', 'added_neighbors', 'tight_corner')
    content = [{k: row[k] for k in fields} for row in entries]
    encoded = json.dumps(content, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    return template.replace('__PAIR_DATA__', encoded).encode()


def render(directory, rows, views, out, export=None, frame=None, workers=4):
    from tempfile import TemporaryDirectory
    by_id = {r['observation_id']: r for r in rows}
    selected = [by_id[v['observation_id']] for v in views]
    if not selected or out.exists() or out.is_symlink():
        raise ValueError('Choose observations and a new output directory')
    files = inputs(directory, selected, export, frame)
    tasks = defaultdict(list)
    for r, v in zip(selected, views):
        key = r['observation_id']
        synthetic = r['crop_id'].startswith('synth_crop_')
        tasks[(*files[key], synthetic)].append((r, v))
    if any(not k[2] for k in tasks):
        import cv2
        cv2.setNumThreads(1)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / 'images'
        (stage / 'tight').mkdir(parents=True)
        (stage / 'context').mkdir()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            result = pool.map(render_group, ((k, batch, stage) for k, batch in tasks.items()))
            entries = sorted((r for batch in result for r in batch), key=lambda r: r['crop_id'])
        write_new(stage/'pairs.jsonl', jsonl(entries).encode())
        write_new(stage/'index.html', viewer(entries))
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path, help='folder with both v0.1 annotation files')
    p.add_argument('--index', type=Path, help='write a new context table')
    p.add_argument('--check', type=Path, help='compare a table with the computed plan')
    p.add_argument('--out', type=Path, help='new directory for local image pairs')
    p.add_argument('--id', help='one representative observation ID for rendering')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--frame', type=Path, help='local frame for the selected ID')
    source.add_argument('--export', type=Path, help='local v9 export with manifest and frames')
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    if (a.frame or a.export or a.id) and not a.out:
        p.error('rendering options require --out')
    if a.frame and not a.id:
        p.error('--frame requires --id')
    if a.workers < 1:
        p.error('choose at least one worker')
    rows = list(read(a.directory))
    views = plan(rows)
    if a.check and a.check.read_bytes() != jsonl(views).encode():
        p.error('context table differs from the computed plan')
    if a.index:
        write_new(a.index, jsonl(views).encode())
    print('All views', len(views), dict(Counter(r['scale'] for r in views)))
    if a.out:
        chosen = [r for r in views if a.id is None or r['observation_id'] == a.id]
        if not chosen:
            p.error('choose a representative observation ID')
        result = render(a.directory, rows, chosen, a.out, a.export, a.frame, a.workers)
        print('Tight crops', len(result), 'wider views', sum(bool(r['context_file']) for r in result))


if __name__ == '__main__':
    main()
