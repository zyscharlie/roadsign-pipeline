"""Produce a local, machine-screened text road-sign dataset from original crops.

The original Workbuddy project is read-only.  Each stage writes a resumable
manifest under --workdir. `run` executes all stages for a bounded batch.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import unicodedata
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


BASE = Path(__file__).resolve().parent
DEFAULT_ORIGINAL = Path('input')
DEFAULT_WORKDIR = BASE / 'results/factory-production'
VID = re.compile(r'BV[0-9A-Za-z]+')
MODEL = 'gemma4:12b'
PROMPT_VERSION = 'batch-grid-v2-traffic-purpose'
EXPORT_SCHEMA_VERSION = 'chinese-ocr-v9'
ACCEPTED_CATEGORIES = frozenset(('traffic_rule','street_name','route_direction',
                                 'public_wayfinding'))
ALL_CATEGORIES = ACCEPTED_CATEGORIES | frozenset(('other_public_notice','commercial',
                                                  'overlay','nontext','uncertain'))
PROMPT = (
    'Two grids show the SAME candidates. Grid 1 has their detected crops; '
    'Grid 2 shows each candidate outlined in RED in the filmed scene. '
    'Evaluate each letter ID separately. Target is a PHYSICAL official sign '
    'whose primary purpose is to regulate or guide travel on a road or walking '
    'route: traffic rules/warnings, street names, route/destination directions, '
    'or public pedestrian wayfinding. It must contain readable WORDS or LETTERS '
    'in native pixels. Numbers may accompany words; pure numbers, unit-only speed '
    'plates, symbols, arrows, shops, ads, buildings, vehicles, video overlays, '
    'maps, wildlife notices, school event boards, and other general public '
    'announcements are excluded even if installed beside a road. '
    'Do not guess blurred words. crop_complete means '
    'the relevant sign panel and its text are not cut off. Return JSON object '
    '{"items":[{"id":"A","road_sign":"yes/no/uncertain",'
    '"text_readable":"yes/no/uncertain",'
    '"crop_complete":"yes/no/uncertain",'
    '"category":"traffic_rule/street_name/route_direction/public_wayfinding/'
    'other_public_notice/commercial/overlay/nontext/uncertain",'
    '"transcription":"only exact readable text",'
    '"reason":"at most eight words"},...]} with exactly these IDs: {ids}.'
)


def jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding='utf-8') as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def array_records(path: Path):
    with path.open(encoding='utf-8') as file:
        for line in file:
            item = line.strip().rstrip(',')
            if item and item not in ('[', ']'):
                yield json.loads(item)


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False)+'\n')


def letter_count(value: str) -> int:
    return sum(unicodedata.category(char).startswith('L') for char in value)


def norm(value: str) -> str:
    return ''.join(char for char in value.casefold() if char.isalnum())


def sign_box_overlap(a: dict,b: dict) -> float:
    x1,y1,x2,y2=a['bbox_xyxy']
    u1,v1,u2,v2=b['bbox_xyxy']
    area=max(0,min(x2,u2)-max(x1,u1))*max(0,min(y2,v2)-max(y1,v1))
    return area/min((x2-x1)*(y2-y1),(u2-u1)*(v2-v1))


def same_sign_after_screen(a: dict,b: dict) -> bool:
    if a['source_id']!=b['source_id']:
        return False
    dt=abs(a['time_sec']-b['time_sec'])
    if dt>15 or a['model_verdict']['category']!=b['model_verdict']['category']:
        return False
    left,right=norm(a['model_transcription']),norm(b['model_transcription'])
    if min(len(left),len(right))<3:
        return False
    similarity=SequenceMatcher(None,left,right).ratio()
    if a['source_frame']==b['source_frame']:
        return similarity>=0.8 and sign_box_overlap(a,b)>=0.6
    x1,y1,x2,y2=a['bbox_xyxy']
    u1,v1,u2,v2=b['bbox_xyxy']
    distance=math.hypot((x1+x2-u1-u2)/(2*a['frame_width']),
                        (y1+y2-v1-v2)/(2*a['frame_height']))
    if distance>0.6:
        return False
    old_match=(similarity>=0.8 and
               (dhash(a['source_crop'])^dhash(b['source_crop'])).bit_count()<=12)
    if old_match:
        return True
    if dt>(5 if min(len(left),len(right))<=8 else 10) or similarity<0.92:
        return False
    vision_left=norm(' '.join(a['vision_ocr_text']))
    vision_right=norm(' '.join(b['vision_ocr_text']))
    return (min(len(vision_left),len(vision_right))>=3 and
            SequenceMatcher(None,vision_left,vision_right).ratio()>=0.65)


def parse_source(value: str) -> str:
    match = VID.search(value)
    if not match:
        raise ValueError(f'No BVID in source image name: {value}')
    return match.group()


def timecode(seconds: float) -> str:
    minutes, tenths = divmod(round(seconds*10), 600)
    hours, minutes = divmod(minutes, 60)
    whole, fraction = divmod(tenths, 10)
    return f'{hours:02d}:{minutes:02d}:{whole:02d}.{fraction}'


def file_sha256(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda:file.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def image_path(path: str) -> Path:
    """Read an exact local stage copy when running with a staged input tree."""
    stage_root=os.environ.get('ROADSIGN_STAGE_ROOT')
    if not stage_root:
        return Path(path)
    source=Path(path)
    if source.parent.name not in ('images','crops'):
        raise ValueError(f'Unsupported staged image path: {source}')
    staged=Path(stage_root)/source.parent.name/source.name
    if not staged.is_file():
        raise FileNotFoundError(f'Missing staged image: {staged}')
    return staged


def index_candidates(args: argparse.Namespace) -> dict:
    original = args.original.expanduser().resolve()
    work = args.workdir.expanduser().resolve()
    backup = original/'data/_annotations_with_source_backup.bak'
    annotation = original/'data/dataset/annotations.json'
    if not backup.is_file() or not annotation.is_file():
        raise FileNotFoundError('Original source backup and annotations.json are both required')
    configuration = {
        'original':str(original),'source':args.source,
        'primary_min_side':args.primary_min_side,
        'rescue_min_side':args.rescue_min_side,
        'rescue_min_conf':args.rescue_min_conf,
        'source_backup_sha256':file_sha256(backup),
        'annotations_sha256':file_sha256(annotation),
    }
    config_path=work/'source-config.json'
    if config_path.exists() and (work/'screen.jsonl').exists():
        previous=json.loads(config_path.read_text(encoding='utf-8'))
        if previous!=configuration:
            raise ValueError('This workdir contains screened results for a different source/configuration')
    rows = []
    count = Counter()
    from itertools import zip_longest
    for old, anon in zip_longest(array_records(backup), array_records(annotation)):
        if old is None or anon is None:
            raise ValueError('Original source backup and anonymized annotations differ in row count')
        if old['time_sec'] != anon['time_sec'] or len(old['signs']) != len(anon['signs']):
            raise ValueError('Original source backup and annotations are not aligned')
        if any(a['bbox_xyxy']!=b['bbox_xyxy'] or
               a.get('ocr_text')!=b.get('ocr_text')
               for a,b in zip(old['signs'],anon['signs'])):
            raise ValueError('Source mapping disagrees with anonymized sign content')
        source_id = parse_source(old['image'])
        if args.source and source_id != args.source:
            continue
        count['frames_seen'] += 1
        for index, sign in enumerate(anon['signs']):
            count['boxes_seen'] += 1
            bbox = [float(x) for x in sign['bbox_xyxy']]
            x1,y1,x2,y2 = bbox
            side = min(x2-x1,y2-y1)
            ocr_text = (sign.get('ocr_text') or '').strip()
            letters = letter_count(ocr_text)
            tier = None
            if letters >= 2 and side >= args.primary_min_side:
                tier = 'primary'
            elif side >= args.rescue_min_side and float(sign['det_conf']) >= args.rescue_min_conf:
                tier = 'ocr_rescue'
            if not tier:
                continue
            crop_name = sign.get('crop_file')
            if not crop_name:
                count['missing_crop_reference'] += 1
                continue
            frame = original/'data/dataset'/anon['image']
            crop = original/'data/dataset'/crop_name
            if not frame.is_file() or not crop.is_file():
                count['missing_file'] += 1
                continue
            ocr_conf = max((float(item.get('conf',0)) for item in sign.get('ocr',[])), default=0.0)
            edge = x1 <= 2 or y1 <= 2 or x2 >= anon['width']-2 or y2 >= anon['height']-2
            item = {
                'id': f"{Path(anon['image']).stem}_b{index}",
                'source_id': source_id,
                'second': float(anon['time_sec']),
                'frame': str(frame),
                'crop': str(crop),
                'bbox_xyxy': bbox,
                'frame_width': int(anon['width']),
                'frame_height': int(anon['height']),
                'ocr_text': ocr_text,
                'ocr_conf': round(ocr_conf,3),
                'det_conf': float(sign['det_conf']),
                'letter_count': letters,
                'min_side': round(side,1),
                'frame_edge': edge,
                'tier': tier,
            }
            rows.append(item)
            count[tier] += 1
    rows.sort(key=lambda r:(r['source_id'],r['second'],r['id']))
    save_json(config_path,configuration)
    save_jsonl(work/'indexed.jsonl',rows)
    result = {'source_filter':args.source,'candidate_count':len(rows),**count,
              'original_read_only':str(original)}
    save_json(work/'index-summary.json',result)
    return result


def dhash(path: str) -> int:
    with Image.open(image_path(path)) as source:
        pixels = np.asarray(source.convert('L').resize((9,8)),dtype=np.int16)
    bits = pixels[:,:-1] > pixels[:,1:]
    value = 0
    for bit in bits.flat:
        value = (value<<1)|int(bit)
    return value


def quality(row: dict) -> tuple[float,float,int]:
    image = cv2.imread(str(image_path(row['crop'])),cv2.IMREAD_GRAYSCALE)
    if image is None:
        return (-1e9,0,0)
    sharpness = float(cv2.Laplacian(image,cv2.CV_64F).var())
    area = max(1,image.shape[0]*image.shape[1])
    score = (math.log1p(area) + 0.40*math.log1p(sharpness)
             + 0.30*row['det_conf'] + 0.20*row['ocr_conf']
             - (2.0 if row['frame_edge'] else 0.0))
    return (round(score,3),round(sharpness,2),area)


def same_event(a: dict,b: dict) -> bool:
    if a['source_id'] != b['source_id'] or abs(a['second']-b['second'])>8:
        return False
    left,right = norm(a['ocr_text']),norm(b['ocr_text'])
    if len(left)>=3 and len(right)>=3 and SequenceMatcher(None,left,right).ratio()>=0.90:
        return True
    return (a['dhash']^b['dhash']).bit_count()<=6


def propose(args: argparse.Namespace) -> dict:
    work = args.workdir.expanduser().resolve()
    rows = list(jsonl(work/'indexed.jsonl'))
    if not rows:
        raise ValueError('No indexed candidates; run index first')
    by_source = defaultdict(list)
    unreadable_crops=0
    for row in rows:
        try:
            row['dhash'] = dhash(row['crop'])
        except OSError:
            unreadable_crops+=1
            continue
        row['quality_score'],row['sharpness'],row['crop_area'] = quality(row)
        by_source[row['source_id']].append(row)
    proposals = []
    for source, candidates in sorted(by_source.items()):
        candidates.sort(key=lambda r:(r['second'],r['id']))
        n = len(candidates)
        parent = list(range(n))
        def find(i):
            while parent[i]!=i:
                parent[i]=parent[parent[i]]
                i=parent[i]
            return i
        def union(i,j):
            parent[find(i)] = find(j)
        for i,row in enumerate(candidates):
            j = i-1
            while j>=0 and row['second']-candidates[j]['second']<=8:
                if same_event(row,candidates[j]):
                    union(i,j)
                j -= 1
        groups = defaultdict(list)
        for i,row in enumerate(candidates):
            groups[find(i)].append(row)
        for group in groups.values():
            group.sort(key=lambda r:(-r['quality_score'],r['id']))
            chosen = group[0]
            proposal = {key:value for key,value in chosen.items() if key!='dhash'}
            proposal['proposal_id'] = chosen['id']
            proposal['group_size'] = len(group)
            proposal['alternates'] = [{
                'id':other['id'],'crop':other['crop'],'second':other['second'],
                'quality_score':other['quality_score']}
                for other in group[1:4]]
            proposals.append(proposal)
    proposals.sort(key=lambda r:(r['source_id'],r['second'],r['proposal_id']))
    save_jsonl(work/'proposals.jsonl',proposals)
    result={'indexed':len(rows),'proposals':len(proposals),
            'unreadable_crops':unreadable_crops,
            'collapsed_repeated_crops':len(rows)-unreadable_crops-len(proposals),
            'sources':len(by_source),'algorithm':'text_similarity_or_crop_dhash_within_8s'}
    save_json(work/'proposal-summary.json',result)
    return result


def font() -> ImageFont.FreeTypeFont:
    path=Path('/System/Library/Fonts/Menlo.ttc')
    return ImageFont.truetype(str(path),32) if path.exists() else ImageFont.load_default()


def candidate_tile(row: dict, context: bool) -> Image.Image:
    with Image.open(image_path(row['frame'] if context else row['crop'])) as source:
        image=source.convert('RGB')
    if context:
        x1,y1,x2,y2=row['bbox_xyxy']
        cx,cy=(x1+x2)/2,(y1+y2)/2
        span=max(350,4*max(x2-x1,y2-y1))
        left,top=max(0,round(cx-span/2)),max(0,round(cy-span/2))
        right,bottom=min(image.width,round(cx+span/2)),min(image.height,round(cy+span/2))
        image=image.crop((left,top,right,bottom))
        ImageDraw.Draw(image).rectangle((x1-left,y1-top,x2-left,y2-top),outline='red',width=8)
    tile=Image.new('RGB',(512,512),'#eeeeee')
    fitted=ImageOps.contain(image,(496,464),Image.Resampling.LANCZOS)
    tile.paste(fitted,((512-fitted.width)//2,40+(464-fitted.height)//2))
    return tile


def mosaic(rows: list[dict], context: bool) -> str:
    side=1 if len(rows)==1 else 2
    canvas=Image.new('RGB',(512*side,512*side),'white')
    draw=ImageDraw.Draw(canvas)
    marker_font=font()
    for index,row in enumerate(rows):
        x,y=(index%side)*512,(index//side)*512
        canvas.paste(candidate_tile(row,context),(x,y))
        draw.text((x+8,y+4),'ABCD'[index],font=marker_font,fill='#d00000')
    buffer=io.BytesIO()
    canvas.save(buffer,format='JPEG',quality=88)
    return base64.b64encode(buffer.getvalue()).decode('ascii')


def screen_batch(rows: list[dict], model: str, timeout: int) -> tuple[dict,float]:
    letters='ABCD'[:len(rows)]
    prompt=PROMPT.replace('{ids}', ', '.join(letters))
    payload={'model':model,'messages':[{'role':'user','content':prompt,
             'images':[mosaic(rows,False),mosaic(rows,True)]}],
             'format':'json','think':False,'stream':False,
             'options':{'temperature':0,'num_predict':900}}
    request=urllib.request.Request('http://127.0.0.1:11434/api/chat',
                data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    start=time.monotonic()
    with urllib.request.urlopen(request,timeout=timeout) as response:
        output=json.loads(json.load(response)['message']['content'])
    elapsed=time.monotonic()-start
    items=output.get('items')
    if not isinstance(items,list):
        raise ValueError('Model response missing items list')
    by_id={item.get('id'):item for item in items if isinstance(item,dict)}
    if set(by_id)!=set(letters):
        raise ValueError(f'Model returned IDs {sorted(by_id)}; expected {list(letters)}')
    for item in by_id.values():
        for key in ('road_sign','text_readable','crop_complete'):
            if item.get(key) not in ('yes','no','uncertain'):
                raise ValueError(f'Invalid {key} in model response')
        if not isinstance(item.get('transcription'),str):
            raise ValueError('Invalid transcription')
        if item.get('category') not in ALL_CATEGORIES:
            raise ValueError('Invalid sign category')
    return by_id,elapsed


def screen_order(rows: list[dict], source: str | None) -> list[dict]:
    rows=[r for r in rows if source is None or r['source_id']==source]
    by_source=defaultdict(list)
    for row in rows:
        by_source[row['source_id']].append(row)
    for group in by_source.values():
        group.sort(key=lambda r:(-r['quality_score'],r['second']))
    order=[]
    queues={key:deque(value) for key,value in sorted(by_source.items())}
    while queues:
        for source_id in list(queues):
            order.append(queues[source_id].popleft())
            if not queues[source_id]:
                del queues[source_id]
    return order


def evaluate_screen_batch(batch: list[dict], model: str, timeout: int) -> tuple[dict,float,set[str]]:
    failed=set()
    try:
        verdicts,elapsed=screen_batch(batch,model,timeout)
    except (OSError,ValueError,json.JSONDecodeError):
        verdicts={}
        elapsed=0.0
        # A malformed four-item answer must not poison the whole batch.
        # Retry each item independently and keep exact errors.
        for letter,item in zip('ABCD',batch):
            try:
                answer,seconds=screen_batch([item],model,timeout)
                verdicts[letter]=answer['A']
                elapsed+=seconds
            except (OSError,ValueError,json.JSONDecodeError) as single_error:
                verdicts[letter]={
                    'road_sign':'uncertain','text_readable':'uncertain',
                    'crop_complete':'uncertain','transcription':'',
                    'category':'uncertain',
                    'reason':f'{type(single_error).__name__}: {str(single_error)[:120]}',
                }
                failed.add(letter)
    return verdicts,elapsed,failed


def screen(args: argparse.Namespace) -> dict:
    work=args.workdir.expanduser().resolve()
    proposals=list(jsonl(work/'proposals.jsonl'))
    if not proposals:
        raise ValueError('No proposals; run propose first')
    target=work/'screen.jsonl'
    prior=list(jsonl(target))
    if any(row.get('prompt_version')!=PROMPT_VERSION or
           row.get('screen_model')!=args.model for row in prior):
        raise ValueError('Existing screen results use a different model/prompt; choose a new workdir')
    latest={row['proposal_id']:row for row in prior}
    done={proposal_id for proposal_id,row in latest.items()
          if 'screen' in row and not row.get('screen_error')}
    todo=[row for row in screen_order(proposals,args.source) if row['proposal_id'] not in done]
    if args.limit>0:
        todo=todo[:args.limit]
    count=0;errors=0;consecutive_failed_batches=0
    batches=(todo[start:start+args.batch_size] for start in range(0,len(todo),args.batch_size))
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, target.open('a',encoding='utf-8') as output:
        pending=deque()
        for _ in range(args.concurrency):
            batch=next(batches,None)
            if batch is not None:
                pending.append((batch,pool.submit(evaluate_screen_batch,batch,args.model,args.timeout)))
        while pending:
            batch,future=pending.popleft()
            verdicts,elapsed,failed=future.result()
            for letter,row in zip('ABCD',batch):
                result={**row,'screen':verdicts[letter],
                        'screen_model':args.model,'prompt_version':PROMPT_VERSION,
                        'batch_elapsed_sec':round(elapsed,2),
                        'screen_error':letter in failed}
                output.write(json.dumps(result,ensure_ascii=False)+'\n')
                count+=1
            errors+=len(failed)
            output.flush()
            print(json.dumps({'screened':count,'errors':errors,'remaining':len(todo)-count}),flush=True)
            if len(failed)==len(batch):
                consecutive_failed_batches+=1
                if consecutive_failed_batches>=3:
                    raise RuntimeError('Three consecutive model batches failed; saved results can be resumed')
            else:
                consecutive_failed_batches=0
            next_batch=next(batches,None)
            if next_batch is not None:
                pending.append((next_batch,pool.submit(evaluate_screen_batch,next_batch,args.model,args.timeout)))
    relevant=sum(args.source is None or row['source_id']==args.source for row in proposals)
    return {'screened_this_run':count,'screened_total':len(done)+count,
            'remaining_in_selected_source':max(0,relevant-len(done)-count),
            'errors':errors,'output':str(target)}


def latest_screens(work: Path) -> list[dict]:
    rows={}
    for row in jsonl(work/'screen.jsonl'):
        rows[row['proposal_id']]=row
    return list(rows.values())


def verify(args: argparse.Namespace) -> dict:
    work=args.workdir.expanduser().resolve()
    output=work/'vision.jsonl'
    prior=list(jsonl(output))
    done={r['path'] for r in prior if not r.get('error')}
    rows=[]
    for row in latest_screens(work):
        if row.get('screen_error'):
            continue
        result=row['screen']
        if (result.get('road_sign')=='yes' and result.get('text_readable')=='yes'
                and result.get('crop_complete')=='yes'
                and letter_count(result.get('transcription',''))>0
                and row['crop'] not in done):
            rows.append({'crop':row['crop'],'proposal_id':row['proposal_id']})
    if not rows:
        return {'verified_this_run':0,'output':str(output)}
    manifest=work/'vision-input.jsonl'
    manifest_rows=[{**row,'crop':str(image_path(row['crop']))} for row in rows]
    save_jsonl(manifest,manifest_rows)
    temp=work/'vision-new.jsonl'
    subprocess.run(['swift',str(BASE/'vision_ocr.swift'),'--manifest',str(manifest),
                    '--output',str(temp)],check=True)
    new=list(jsonl(temp))
    if len(new)!=len(rows):
        raise ValueError('Vision OCR did not return one row per selected crop')
    for result,staged,original in zip(new,manifest_rows,rows):
        if result['path']!=staged['crop']:
            raise ValueError('Vision OCR returned an unexpected crop path')
        result['path']=original['crop']
    with output.open('a',encoding='utf-8') as file:
        for row in new:
            file.write(json.dumps(row,ensure_ascii=False)+'\n')
    temp.unlink()
    manifest.unlink()
    return {'verified_this_run':len(new),'ocr_errors':sum(bool(r.get('error')) for r in new),
            'output':str(output)}


def assign_visual_split_groups(rows: list[dict]) -> dict:
    """Keep pixel-near-identical signs and their source videos in one split."""
    visual_parent=list(range(len(rows)))
    source_parent={row['source_id']:row['source_id'] for row in rows}

    def find(parent, key):
        while parent[key]!=key:
            parent[key]=parent[parent[key]]
            key=parent[key]
        return key

    def union(parent, left, right):
        left,right=find(parent,left),find(parent,right)
        if left!=right:
            parent[max(left,right)]=min(left,right)

    # Any two 64-bit hashes within six bit flips share at least one of
    # seven non-overlapping chunks. This avoids a full quadratic scan.
    chunks=((0,9),(9,9),(18,9),(27,9),(36,9),(45,9),(54,10))
    lookup=defaultdict(list)
    hashes=[]
    texts=[]
    pixel_cache={}

    def pixels(index):
        if index not in pixel_cache:
            with Image.open(image_path(rows[index]['source_crop'])) as image:
                ratio=image.width/image.height
                bitmap=np.asarray(image.convert('RGB').resize((64,64)),dtype=np.int16)
            pixel_cache[index]=(bitmap,ratio)
        return pixel_cache[index]

    near_pairs=0
    for index,row in enumerate(rows):
        value=dhash(row['source_crop'])
        text_value=norm(row['model_transcription'])
        keys=[(part,(value>>shift)&((1<<width)-1))
              for part,(shift,width) in enumerate(chunks)]
        candidates=set()
        for key in keys:
            candidates.update(lookup[key])
        for other in candidates:
            if (value^hashes[other]).bit_count()>6:
                continue
            if SequenceMatcher(None,text_value,texts[other]).ratio()<0.85:
                continue
            current_bitmap,current_ratio=pixels(index)
            other_bitmap,other_ratio=pixels(other)
            if abs(math.log(current_ratio/other_ratio))>0.08:
                continue
            if float(np.abs(current_bitmap-other_bitmap).mean()/255)>0.08:
                continue
            union(visual_parent,index,other)
            union(source_parent,row['source_id'],rows[other]['source_id'])
            near_pairs+=1
        for key in keys:
            lookup[key].append(index)
        hashes.append(value)
        texts.append(text_value)

    visual_groups=defaultdict(list)
    source_groups=defaultdict(list)
    for index,row in enumerate(rows):
        visual_groups[find(visual_parent,index)].append(index)
    for source_id in source_parent:
        source_groups[find(source_parent,source_id)].append(source_id)
    for group in visual_groups.values():
        group_id=min(rows[index]['proposal_id'] for index in group)
        for index in group:
            rows[index]['visual_group_id']=group_id
            rows[index]['visual_group_size']=len(group)
    members=defaultdict(list)
    for row in rows:
        group_id=min(source_groups[find(source_parent,row['source_id'])])
        row['split_group_id']=group_id
        members[group_id].append(row)
    targets={'train':0.8*len(rows),'val':0.1*len(rows),'test':0.1*len(rows)}
    counts=Counter()
    for group_id,group in sorted(members.items(),key=lambda item:(-len(item[1]),item[0])):
        split=max(('train','val','test'),key=lambda name:(targets[name]-counts[name],
                                                      {'train':2,'val':1,'test':0}[name]))
        for row in group:
            row['split']=split
        counts[split]+=len(group)
    return {'near_duplicate_pairs':near_pairs,
            'visual_groups_with_multiple_images':sum(len(group)>1 for group in visual_groups.values()),
            'source_split_groups':len(source_groups),
            'split_strategy':'balanced_by_image_count_after_pixel_source_grouping_v2',
            'visual_match_max_rgb_mae':0.08}


def export(args: argparse.Namespace) -> dict:
    work=args.workdir.expanduser().resolve()
    screens=latest_screens(work)
    if not screens:
        raise ValueError('No screened proposals; run screen first')
    exclusions=list(jsonl(work/'qa_exclusions.jsonl'))
    if len({row['proposal_id'] for row in exclusions})!=len(exclusions):
        raise ValueError('Duplicate proposal_id in qa_exclusions.jsonl')
    exclusion_by_id={row['proposal_id']:row for row in exclusions}
    unknown_ids=set(exclusion_by_id)-{row['proposal_id'] for row in screens}
    if unknown_ids:
        raise ValueError(f'Unknown QA exclusion IDs: {sorted(unknown_ids)}')
    source_config=json.loads((work/'source-config.json').read_text(encoding='utf-8'))
    frame_log=Path(source_config['original'])/'data/frames/frames.jsonl'
    stage_root=os.environ.get('ROADSIGN_STAGE_ROOT')
    if stage_root:
        video_titles=json.loads((Path(stage_root)/'video_titles.json').read_text(encoding='utf-8'))
    else:
        video_titles={}
        for metadata in jsonl(frame_log):
            if metadata.get('vid') and metadata.get('title'):
                video_titles.setdefault(metadata['vid'],metadata['title'])
    vision={row['path']:row for row in jsonl(work/'vision.jsonl') if not row.get('error')}
    vision_zh={row['path']:row for row in jsonl(work/'vision_zh.jsonl') if not row.get('error')}
    accepted=[];quarantine=[]
    for row in screens:
        model=row['screen']
        independent=vision.get(row['crop'])
        chinese=vision_zh.get(row['crop'])
        reasons=[]
        if row.get('screen_error'):reasons.append('model_screen_error')
        if model.get('road_sign')!='yes':reasons.append('model_not_public_road_sign')
        if model.get('category') not in ACCEPTED_CATEGORIES:
            reasons.append('not_traffic_or_wayfinding_purpose')
        if model.get('text_readable')!='yes' or letter_count(model.get('transcription',''))==0:
            reasons.append('model_text_not_readable')
        if model.get('crop_complete')!='yes':reasons.append('model_crop_not_complete')
        if row.get('frame_edge'):reasons.append('sign_touches_video_frame_edge')
        if row['proposal_id'] in exclusion_by_id:
            reasons.append('visual_audit_excluded')
        if independent is None:reasons.append('independent_ocr_missing')
        elif sum(letter_count(s) for s in independent.get('strings',[]))<3:
            reasons.append('independent_ocr_insufficient_letters')
        record={
            'proposal_id':row['proposal_id'],'source_id':row['source_id'],
            'source_video_title':video_titles.get(row['source_id']),
            'source_video_url':f"https://www.bilibili.com/video/{row['source_id']}",
            'time_sec':row['second'],'timecode':timecode(row['second']),
            'source_crop':row['crop'],
            'source_frame':row['frame'],'bbox_xyxy':row['bbox_xyxy'],
            'bbox_coordinate_system':'pixel_xyxy_top_left_on_original_frame',
            'frame_id':Path(row['frame']).stem,
            'frame_width':row['frame_width'],'frame_height':row['frame_height'],
            'original_ocr_text':row['ocr_text'],
            'vision_ocr_text':independent.get('strings',[]) if independent else [],
            'vision_zh_ocr_text':chinese.get('strings',[]) if chinese else [],
            'model_transcription':model.get('transcription',''),
            'ocr':{
                'original':{'text':row['ocr_text'],'confidence':row.get('ocr_conf'),
                            'status':'machine_unverified'},
                'vision':{'engine':'macos_vision','status':'machine_unverified',
                          'box_coordinate_system':'normalized_xywh_bottom_left_on_crop',
                          'lines':[{'text':value,
                                    'confidence':independent.get('confidences',[])[index]
                                      if index<len(independent.get('confidences',[])) else None,
                                    'box_xywh':independent.get('boxes_normalized_xywh',[])[index]
                                      if index<len(independent.get('boxes_normalized_xywh',[])) else None}
                                   for index,value in enumerate(independent.get('strings',[]))]
                          if independent else []},
                'vision_zh':{'engine':'macos_vision','languages':['zh-Hans','en-US'],
                             'upscale_factor':chinese.get('upscale_factor') if chinese else None,
                             'status':'machine_unverified',
                             'box_coordinate_system':'normalized_xywh_bottom_left_on_crop',
                             'lines':[{'text':value,
                                       'confidence':chinese.get('confidences',[])[index]
                                         if index<len(chinese.get('confidences',[])) else None,
                                       'box_xywh':chinese.get('boxes_normalized_xywh',[])[index]
                                         if index<len(chinese.get('boxes_normalized_xywh',[])) else None}
                                      for index,value in enumerate(chinese.get('strings',[]))]
                             if chinese else []},
                'visual_model':{'model':row['screen_model'],
                                'prompt_version':row['prompt_version'],
                                'text':model.get('transcription',''),
                                'status':'machine_unverified'},
                'verified_text':None,
            },
            'canonical_text':None,
            'text_label_verified':False,
            'image_label':'road_sign_with_readable_text',
            'model_verdict':{key:model.get(key) for key in
                             ('road_sign','text_readable','crop_complete','category','reason')},
            'tier':row['tier'],'group_size':row['group_size'],
            'quality_score':row['quality_score'],
            'screen_model':row['screen_model'],
            'screen_prompt_version':row['prompt_version'],
            'source_status':'local_source_rights_unverified',
            'quality_status':'machine_screened_unverified',
            'public_release':False,
        }
        if row['proposal_id'] in exclusion_by_id:
            record['visual_audit_exclusion']=exclusion_by_id[row['proposal_id']]
        if reasons:
            quarantine.append({**record,'reasons':reasons})
        else:
            accepted.append(record)
    # Group only source-local, temporally nearby signs with matching text and
    # geometry. Same-frame text alone is insufficient: two physical signs can
    # say the same thing while pointing in different directions.
    before_dedup=len(accepted)
    accepted.sort(key=lambda r:(r['source_id'],r['time_sec'],r['proposal_id']))
    parent=list(range(len(accepted)))
    bounds=[(row['time_sec'],row['time_sec']) for row in accepted]
    members={index:[index] for index in range(len(accepted))}
    def find(index):
        while parent[index]!=index:
            parent[index]=parent[parent[index]]
            index=parent[index]
        return index
    for i,left in enumerate(accepted):
        j=i+1
        while j<len(accepted) and accepted[j]['source_id']==left['source_id'] and accepted[j]['time_sec']-left['time_sec']<=15:
            right=accepted[j]
            a,b=find(i),find(j)
            if a!=b and same_sign_after_screen(left,right):
                low=min(bounds[a][0],bounds[b][0])
                high=max(bounds[a][1],bounds[b][1])
                same_frame_compatible=all(
                    accepted[u]['source_frame']!=accepted[v]['source_frame'] or
                    sign_box_overlap(accepted[u],accepted[v])>=0.6
                    for u in members[a] for v in members[b])
                if high-low<=15 and same_frame_compatible:
                    parent[b]=a
                    bounds[a]=(low,high)
                    members[a].extend(members.pop(b))
            j+=1
    groups=defaultdict(list)
    for index,row in enumerate(accepted):
        groups[find(index)].append(row)
    accepted=[]
    for group in groups.values():
        best=max(group,key=lambda r:(r['quality_score'],r['proposal_id']))
        accepted.append(best)
        for row in group:
            if row is not best:
                quarantine.append({**row,'reasons':['same_sign_nearby_frame'],
                                   'duplicate_of':best['proposal_id']})
    split_group_summary=assign_visual_split_groups(accepted)
    used_titles={row['source_id']:video_titles.get(row['source_id']) for row in screens}
    digest=hashlib.sha256(EXPORT_SCHEMA_VERSION.encode()+
                          json.dumps(used_titles,ensure_ascii=False,sort_keys=True).encode()+
                          json.dumps(exclusions,ensure_ascii=False,sort_keys=True).encode()+
                          (work/'screen.jsonl').read_bytes())
    if (work/'vision.jsonl').exists():
        digest.update((work/'vision.jsonl').read_bytes())
    if (work/'vision_zh.jsonl').exists():
        digest.update((work/'vision_zh.jsonl').read_bytes())
    digest=digest.hexdigest()[:12]
    destination=work/'exports'/f'dataset-{digest}'
    destination.mkdir(parents=True,exist_ok=True)
    images=destination/'images'
    images.mkdir(exist_ok=True)
    frames=destination/'frames'
    frames.mkdir(exist_ok=True)
    frame_index={}
    for row in accepted:
        source=image_path(row['source_crop'])
        target=images/(row['proposal_id']+'.jpg')
        if not target.exists():
            shutil.copy2(source,target)
        elif hashlib.sha256(target.read_bytes()).digest()!=hashlib.sha256(source.read_bytes()).digest():
            raise ValueError(f'Existing export image differs from source: {target}')
        row['image']='images/'+target.name
        row['image_sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
        with Image.open(target) as image:
            row['crop_width'],row['crop_height']=image.size
        frame_source=image_path(row['source_frame'])
        frame_target=frames/frame_source.name
        if frame_target.name not in frame_index:
            if not frame_target.exists():
                shutil.copy2(frame_source,frame_target)
            frame_hash=file_sha256(frame_source)
            if file_sha256(frame_target)!=frame_hash:
                raise ValueError(f'Exported frame differs from source: {frame_target}')
            with Image.open(frame_target) as frame_image:
                frame_width,frame_height=frame_image.size
            frame_index[frame_target.name]={
                'frame_id':row['frame_id'],'frame_image':'frames/'+frame_target.name,
                'frame_image_sha256':frame_hash,
                'frame_width':frame_width,'frame_height':frame_height,
                'source_id':row['source_id'],'source_video_url':row['source_video_url'],
                'time_sec':row['time_sec'],'timecode':row['timecode']}
        frame_record=frame_index[frame_target.name]
        if frame_record['source_id']!=row['source_id'] or frame_record['time_sec']!=row['time_sec']:
            raise ValueError(f'Frame name collision: {frame_target.name}')
        row.update({key:frame_record[key] for key in
                    ('frame_image','frame_image_sha256','frame_width','frame_height')})
    save_jsonl(destination/'manifest.jsonl',accepted)
    save_jsonl(destination/'frames.jsonl',list(frame_index.values()))
    save_jsonl(destination/'quarantine.jsonl',quarantine)
    save_jsonl(destination/'qa_exclusions.jsonl',exclusions)
    split_dir=destination/'splits'
    split_dir.mkdir(exist_ok=True)
    for split in ('train','val','test'):
        (split_dir/f'{split}.txt').write_text(
            ''.join(row['image']+'\n' for row in accepted if row['split']==split),
            encoding='utf-8')
    preview_rows=[]
    for row in accepted:
        x1,y1,x2,y2=row['bbox_xyxy']
        fw,fh=row['frame_width'],row['frame_height']
        preview_rows.append({
            'id':row['proposal_id'],'crop':row['image'],'frame':row['frame_image'],
            'box':[round(100*x1/fw,4),round(100*y1/fh,4),
                   round(100*(x2-x1)/fw,4),round(100*(y2-y1)/fh,4)],
            'source':row['source_id'],'url':row['source_video_url'],
            'time':row['timecode'],'title':row['source_video_title'] or '',
            'category':row['model_verdict'].get('category') or '',
            'original':row['original_ocr_text'],
            'vision':' | '.join(item['text'] for item in row['ocr']['vision']['lines']),
            'zh':' | '.join(item['text'] for item in row['ocr']['vision_zh']['lines']),
            'model':row['model_transcription']})
    preview_data=json.dumps(preview_rows,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    page=('''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>本地带字路牌数据集</title><style>
body{font:16px system-ui,-apple-system,sans-serif;background:#f0f3f1;color:#183a32;margin:0 auto;padding:14px;max-width:1100px}
h1{font-size:clamp(1.5rem,5vw,2.2rem);margin:0}p{line-height:1.5}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:14px}
header{background:#174a3d;color:white;padding:18px;border-radius:12px;margin-bottom:12px}header p{margin-bottom:0}
.controls{position:sticky;top:0;background:#f0f3f1;padding:8px 0 12px;z-index:2;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
input,select{font:inherit;padding:11px;border:1px solid #abc2b8;border-radius:9px;background:white;min-width:0}input{flex:1 1 220px}select{flex:0 1 210px}
article{background:white;border-radius:12px;overflow:hidden;box-shadow:0 2px 12px #183a3220}article>.crop{display:block;box-sizing:border-box;width:100%;height:240px;object-fit:contain;padding:10px;background:#e6ebe7}
.body{padding:12px;display:flex;flex-direction:column;gap:6px}small{color:#587168}a{color:#176a53}details{margin-top:6px}summary{cursor:pointer;color:#176a53;font-weight:600;padding:8px 0}
.frame{position:relative;margin:8px 0}.frame img{display:block;width:100%;height:auto}.bbox{position:absolute;border:2px solid #e42d27;box-sizing:border-box;pointer-events:none}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7f5;padding:7px;margin:2px 0 8px;font:12px/1.4 ui-monospace,monospace}
#sentinel{height:30px}
</style><header><h1>本地带字路牌候选</h1><p>'''+str(len(accepted))+
          ''' 张机器筛选图片。点开卡片可看对应原帧、红框和三路机器识字。仅增量加载卡片，手机可连续滚动。来源使用条件和独立质量验收尚未完成，不作公开发布。</p></header>
<div class="controls"><input id="search" type="search" placeholder="搜索视频、时间、路牌文字或编号"><select id="category"><option value="">全部类别</option><option value="traffic_rule">交通规则</option><option value="street_name">街名</option><option value="route_direction">路线指引</option><option value="public_wayfinding">公共步行导向</option></select><span id="count"></span></div>
<main id="grid" class="grid"></main><div id="sentinel"></div>
<script type="application/json" id="records">'''+preview_data+'''</script>
<script>
const rows=JSON.parse(document.getElementById('records').textContent);
const grid=document.getElementById('grid'),count=document.getElementById('count');
const search=document.getElementById('search'),category=document.getElementById('category');
for(const r of rows)r.hay=[r.id,r.source,r.time,r.title,r.category,r.original,r.vision,r.zh,r.model].join(' ').toLocaleLowerCase();
let shown=rows,offset=0;
function node(tag,cls,value){const e=document.createElement(tag);if(cls)e.className=cls;if(value!==undefined)e.textContent=value;return e}
function field(parent,label,value){parent.append(node('small','',label));parent.append(node('pre','',value||'（无结果）'))}
function card(r){
 const a=node('article');const crop=node('img','crop');crop.src=r.crop;crop.loading='lazy';crop.alt='路牌裁剪图';a.append(crop);
 const body=node('div','body');body.append(node('b','',`裁剪图 · ${r.id}`));
 const meta=node('small');const link=node('a','',r.source);link.href=r.url;link.target='_blank';link.rel='noopener noreferrer';meta.append(link,document.createTextNode(` · ${r.time} · ${r.category}`));body.append(meta,node('small','',r.title));
 const details=node('details');details.append(node('summary','','查看原帧、红框与 OCR'));
 const frame=node('div','frame');const img=node('img');img.alt='对应原视频帧';const box=node('span','bbox');
 [box.style.left,box.style.top,box.style.width,box.style.height]=r.box.map(x=>`${x}%`);frame.append(img,box);details.append(frame);
 details.addEventListener('toggle',()=>{if(details.open&&!img.hasAttribute('src'))img.src=r.frame});
 field(details,'原项目 OCR（未核实）',r.original);field(details,'原多语言 Vision OCR（未核实）',r.vision);field(details,'中文优先 Vision OCR（未核实）',r.zh);field(details,'视觉模型转写（未核实）',r.model);
 body.append(details);a.append(body);return a;
}
function more(){if(offset>=shown.length)return;const frag=document.createDocumentFragment();for(const r of shown.slice(offset,offset+24))frag.append(card(r));offset+=24;grid.append(frag)}
function filter(){const q=search.value.trim().toLocaleLowerCase(),cat=category.value;shown=rows.filter(r=>(!cat||r.category===cat)&&(!q||r.hay.includes(q)));offset=0;grid.replaceChildren();count.textContent=`${shown.length} 张`;more()}
search.addEventListener('input',filter);category.addEventListener('change',filter);
new IntersectionObserver(entries=>{if(entries[0].isIntersecting)more()},{rootMargin:'500px'}).observe(document.getElementById('sentinel'));
filter();
</script></html>''')
    (destination/'preview.html').write_text(page,encoding='utf-8')
    review_template=(BASE/'review_template.txt').read_text(encoding='utf-8')
    (destination/'review.html').write_text(
        review_template.replace('__DATASET__',destination.name)
        .replace('__DATA__',preview_data),
        encoding='utf-8')
    result={'screened':len(screens),'model_and_ocr_accepted_before_dedup':before_dedup,
            'duplicates_collapsed':before_dedup-len(accepted),
            'machine_accepted':len(accepted),
            'quarantined':len(quarantine),'export_dir':str(destination),
            'unique_source_frames':len(frame_index),
            'paired_frame_storage':'copy',
            'export_schema_version':EXPORT_SCHEMA_VERSION,
            'visual_audit_exclusions':len(exclusions),
            **split_group_summary,
            'split_counts':dict(Counter(row['split'] for row in accepted)),
            'source_rights_checked':False,'human_quality_verified':False}
    save_json(destination/'summary.json',result)
    return result


def status(args: argparse.Namespace) -> dict:
    work=args.workdir.expanduser().resolve()
    indexed=sum(1 for _ in jsonl(work/'indexed.jsonl'))
    proposed=sum(1 for _ in jsonl(work/'proposals.jsonl'))
    screens=latest_screens(work)
    verified={row['path'] for row in jsonl(work/'vision.jsonl') if not row.get('error')}
    successful=sum(not row.get('screen_error') for row in screens)
    return {'indexed':indexed,'proposed':proposed,
            'screened':successful,
            'screen_errors':sum(bool(row.get('screen_error')) for row in screens),
            'remaining':max(0,proposed-successful),
            'vision_verified_crops':len(verified),'workdir':str(work)}


def parser() -> argparse.ArgumentParser:
    command=argparse.ArgumentParser(description=__doc__)
    commands=command.add_subparsers(dest='command',required=True)
    for name in ('index','propose','screen','verify','export','status','run'):
        sub=commands.add_parser(name)
        sub.add_argument('--workdir',type=Path,default=DEFAULT_WORKDIR)
        if name in ('index','run'):
            sub.add_argument('--original',type=Path,default=DEFAULT_ORIGINAL)
            sub.add_argument('--source',help='optional BVID; run one video in an isolated workdir')
            sub.add_argument('--primary-min-side',type=float,default=24)
            sub.add_argument('--rescue-min-side',type=float,default=60)
            sub.add_argument('--rescue-min-conf',type=float,default=0.35)
        if name=='screen':
            sub.add_argument('--source',help='optional BVID filter')
        if name in ('screen','run'):
            sub.add_argument('--limit',type=int,default=16,
                             help='new proposals to screen this invocation; 0 means all')
            sub.add_argument('--batch-size',type=int,default=4,choices=(1,2,3,4))
            sub.add_argument('--concurrency',type=int,default=1,choices=(1,2),
                             help='parallel model requests; 2 was faster on an eight-image local comparison')
            sub.add_argument('--model',default=MODEL)
            sub.add_argument('--timeout',type=int,default=180)
    return command


def main() -> None:
    args=parser().parse_args()
    if args.command=='index':result=index_candidates(args)
    elif args.command=='propose':result=propose(args)
    elif args.command=='screen':result=screen(args)
    elif args.command=='verify':result=verify(args)
    elif args.command=='export':result=export(args)
    elif args.command=='status':result=status(args)
    else:
        result={'index':index_candidates(args), 'propose':propose(args),
                'screen':screen(args), 'verify':verify(args), 'export':export(args)}
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
