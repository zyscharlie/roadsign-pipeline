"""Project a private, accepted v9 manifest onto two annotation-only tables."""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from validate import CATEGORIES, SPLITS, validate_dataset

# A previously accepted train upload and a probable repost of the same recording.
PAIR = ("BV1UxE36fEoq", "BV1c7MH6SEch")
V9 = "0205a2c40ae888247053e151df2ff885648ada2388cc52072df7049321e36c81"
GROUP_KEYS = ("source_id", "frame_id", "frame_image_sha256", "image_sha256",
              "visual_group_id", "split_group_id")


def project(rows, same_source=()):
    """Fail closed on ambiguous partitions. Retain every accepted occurrence."""
    groups = defaultdict(list)
    partitions = {}
    source_splits = {}
    for row in rows:
        source = row["source_id"]
        if not re.fullmatch(r"BV[a-zA-Z0-9]{10}", source):
            raise ValueError("invalid public source ID")
        if not re.fullmatch(r"img_[0-9]+_b[0-9]+", row["proposal_id"]):
            raise ValueError("invalid observation ID")
        if not re.fullmatch(r"[0-9a-f]{64}", row["image_sha256"]):
            raise ValueError("invalid crop digest")
        if row["model_verdict"]["category"] not in CATEGORIES:
            raise ValueError("unknown category")
        if row["quality_status"] != "machine_screened_unverified" or row.get("reasons"):
            raise ValueError("expected accepted records only")
        split = row["split"]
        if split not in SPLITS or source_splits.setdefault(source, split) != split:
            raise ValueError("invalid or inconsistent input split")
    overrides = {}
    for first, other in same_source:
        if first not in source_splits or other not in source_splits:
            raise ValueError("unknown source in regrouping request")
        for source in (first, other):
            if overrides.setdefault(source, source_splits[first]) != source_splits[first]:
                raise ValueError("inconsistent regrouping requests")
    observations = []
    changed = 0
    for row in sorted(rows, key=lambda r: r["proposal_id"]):
        source = row["source_id"]
        split = overrides.get(source, row["split"])
        changed += split != row["split"]
        for field in GROUP_KEYS:
            if not row[field] or partitions.setdefault((field, row[field]), split) != split:
                raise ValueError(f"missing or cross-split group in {field}")
        cid = row["image_sha256"]
        groups[cid].append(row)
        # Never copy an entire source record, including nested model output.
        observations.append(dict(observation_id=row["proposal_id"], crop_id=cid,
                                 source_id=source, time_sec=row["time_sec"],
                                 frame_width=row["frame_width"], frame_height=row["frame_height"],
                                 bbox_xyxy=row["bbox_xyxy"]))
    crops = []
    for cid, group in sorted(groups.items()):
        rep = group[0]
        categories = {r["model_verdict"]["category"] for r in group}
        if len({(r["crop_width"], r["crop_height"]) for r in group}) != 1:
            raise ValueError("inconsistent dimensions within a crop group")
        conflict = len(categories) > 1
        crops.append(dict(crop_id=cid, representative_observation_id=rep["proposal_id"],
                          split=partitions["image_sha256", cid],
                          category=None if conflict else next(iter(categories)),
                          category_conflict=conflict, crop_width=rep["crop_width"],
                          crop_height=rep["crop_height"], label_status="machine_unverified"))
    errors, stats = validate_dataset(observations, crops)
    if errors:
        raise ValueError(errors[:3])
    by_id = {c["crop_id"]: c["split"] for c in crops}
    stats.update(changed=changed, conflicts=sum(c["category_conflict"] for c in crops),
                 by_observation=Counter(by_id[o["crop_id"]] for o in observations),
                 by_crop=Counter(by_id.values()))
    return observations, crops, stats


def build(manifest, out, frozen=False, same_source=()):
    data = manifest.read_bytes()
    if frozen:
        if hashlib.sha256(data).hexdigest() != V9 or same_source:
            raise ValueError("expected the original v9 manifest and fixed grouping")
        same_source = [PAIR]
    tables = project([json.loads(line) for line in data.splitlines()], same_source)
    obs, crops, stats = tables
    if frozen and (stats["changed"] != 7 or stats["conflicts"] != 3
                   or stats["sources"] != 461
                   or stats["by_observation"] != dict(train=7004, val=875, test=868)
                   or stats["by_crop"] != dict(train=6970, val=875, test=868)):
        raise ValueError("unexpected v0.1 release counts")
    out.mkdir(parents=True, exist_ok=False)
    for name, table in [("observations", obs), ("crops", crops)]:
        with (out / f"{name}.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for row in table:
                f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--out", type=Path, required=True, help="new directory")
    p.add_argument("--frozen-v01", action="store_true", help="check v9 digest and regroup known pair")
    p.add_argument("--same-source", nargs=2, action="append", default=[],
                   metavar=("KEEP_SPLIT_OF", "MOVE_SOURCE"))
    args = p.parse_args()
    print(json.dumps(build(args.manifest, args.out, args.frozen_v01, args.same_source), indent=2))
