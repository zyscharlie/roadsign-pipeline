"""Join the two public tables and optionally check a local source frame."""
import argparse
import hashlib
import json
from pathlib import Path

from validate import validate_dataset


def read(directory):
    def rows(name):
        with (directory / name).open(encoding="utf-8") as f:
            return [json.loads(line) for line in f]
    obs = rows("observations.jsonl")
    crops = rows("crops.jsonl")
    errors, _ = validate_dataset(obs, crops)
    if errors:
        raise ValueError(errors[:3])
    lookup = {c["crop_id"]: c for c in crops}
    for item in obs:
        yield {**item, **lookup[item["crop_id"]]}


def crop_bytes(row, frame):
    """Use the original default JPEG encoder or the demo's PNG encoder."""
    rect = tuple(map(int, row["bbox_xyxy"]))
    expected = row["frame_width"], row["frame_height"]
    if row["crop_id"].startswith("synth_crop_"):
        from io import BytesIO
        from PIL import Image
        with Image.open(frame) as image:
            if image.size != expected:
                raise ValueError("frame dimensions differ")
            out = BytesIO()
            image.crop(rect).save(out, format="PNG", optimize=False)
            return out.getvalue()
    import cv2
    image = cv2.imread(str(frame))
    if image is None or image.shape[1::-1] != expected:
        raise ValueError("frame unreadable or dimensions differ")
    x1, y1, x2, y2 = rect
    ok, encoded = cv2.imencode(".jpg", image[y1:y2, x1:x2])
    if not ok:
        raise ValueError("JPEG encode failed")
    return encoded.tobytes()


def check(row, frame):
    data = crop_bytes(row, frame)
    return data, hashlib.sha256(data).hexdigest() == row["crop_id"].removeprefix("synth_crop_")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("observation_id")
    p.add_argument("--frame", type=Path)
    p.add_argument("--out", type=Path, help="new PNG for demo or JPEG for real frame")
    args = p.parse_args()
    if args.out and not args.frame:
        p.error("--out requires --frame")
    row = next((x for x in read(args.directory) if x["observation_id"] == args.observation_id), None)
    if row is None:
        p.error("unknown observation ID")
    print(json.dumps(row, indent=2))
    if args.frame:
        data, match = check(row, args.frame)
        if args.out:
            with args.out.open("xb") as f:
                f.write(data)
        if not match:
            raise SystemExit("Digest mismatch. Check frame, timestamp, rendition and encoder.")
        print("Exact crop digest match")


if __name__ == "__main__":
    main()
