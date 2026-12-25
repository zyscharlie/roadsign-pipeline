#!/usr/bin/env python3
"""Validate a pair of road-sign observation and crop JSON Lines manifests."""

import argparse
import json
import math
import sys
from pathlib import Path


OBSERVATION_FIELDS = (
    "observation_id",
    "crop_id",
    "source_id",
    "time_sec",
    "frame_width",
    "frame_height",
    "bbox_xyxy",
)
CROP_FIELDS = (
    "crop_id",
    "representative_observation_id",
    "split",
    "category",
    "category_conflict",
    "crop_width",
    "crop_height",
    "label_status",
)
CATEGORIES = (
    "traffic_rule",
    "route_direction",
    "street_name",
    "public_wayfinding",
)
SPLITS = ("train", "val", "test")
LABEL_STATUS = "machine_unverified"


def _is_nonempty_string(value):
    return isinstance(value, str) and bool(value.strip())


def _is_finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and (isinstance(value, int) or math.isfinite(value))
    )


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _reject_constant(value):
    raise ValueError(f"non-standard JSON constant {value!r}")


def _no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate object key {key!r}")
        result[key] = value
    return result


def read_jsonl_items(path, label):
    """Read JSONL objects and return ([(location, row)], syntax_errors)."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [], [f"{label}: cannot read UTF-8 JSONL: {exc}"]

    items = []
    errors = []
    for line_number, line in enumerate(text.splitlines(), 1):
        location = f"{label} line {line_number}"
        if not line.strip():
            errors.append(f"{location}: empty line")
            continue
        try:
            row = json.loads(
                line,
                object_pairs_hook=_no_duplicate_keys,
                parse_constant=_reject_constant,
            )
        except (json.JSONDecodeError, ValueError) as exc:
            errors.append(f"{location}: invalid JSON: {exc}")
            continue
        if not isinstance(row, dict):
            errors.append(f"{location}: row must be a JSON object")
            continue
        items.append((location, row))
    return items, errors


def _check_fields(label, row, expected_fields, errors):
    present = set(row)
    expected = set(expected_fields)
    missing = sorted(expected - present)
    extra = sorted(present - expected)
    if missing:
        errors.append(f"{label}: missing field(s): {', '.join(missing)}")
    if extra:
        errors.append(f"{label}: extra field(s): {', '.join(extra)}")


def _check_bbox(row):
    """Return (error or None, (truncated_width, truncated_height) or None)."""
    bbox = row.get("bbox_xyxy")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return "bbox_xyxy must be a list of four numbers", None
    if not all(_is_finite_number(value) for value in bbox):
        return "bbox_xyxy coordinates must be finite numbers", None
    if not all(value >= 0 for value in bbox):
        return "bbox_xyxy coordinates must be nonnegative", None
    x1, y1, x2, y2 = bbox
    if x1 >= x2:
        return "bbox_xyxy x1 must be < x2", None
    if y1 >= y2:
        return "bbox_xyxy y1 must be < y2", None
    frame_width = row.get("frame_width")
    frame_height = row.get("frame_height")
    if _is_int(frame_width) and frame_width > 0 and x2 > frame_width:
        return "bbox_xyxy x2 exceeds frame_width", None
    if _is_int(frame_height) and frame_height > 0 and y2 > frame_height:
        return "bbox_xyxy y2 exceeds frame_height", None
    tx1, ty1, tx2, ty2 = (math.trunc(value) for value in bbox)
    return None, (tx2 - tx1, ty2 - ty1)


def _validate_items(observation_items, crop_items):
    errors = []
    if not observation_items or not crop_items:
        errors.append("both files must contain at least one record")

    observation_records = []
    for label, row in observation_items:
        if not isinstance(row, dict):
            errors.append(f"{label}: row must be a JSON object")
            continue
        _check_fields(label, row, OBSERVATION_FIELDS, errors)

        for field in ("observation_id", "crop_id", "source_id"):
            if not _is_nonempty_string(row.get(field)):
                errors.append(f"{label}: {field} must be a nonempty string")

        time_sec = row.get("time_sec")
        if not _is_finite_number(time_sec):
            errors.append(f"{label}: time_sec must be a finite number")
        elif time_sec < 0:
            errors.append(f"{label}: time_sec must be nonnegative")

        for field in ("frame_width", "frame_height"):
            value = row.get(field)
            if not _is_int(value) or value <= 0:
                errors.append(f"{label}: {field} must be a positive integer")

        bbox_error, _ = _check_bbox(row)
        if bbox_error:
            errors.append(f"{label}: {bbox_error}")
        observation_records.append((label, row))

    crop_records = []
    for label, row in crop_items:
        if not isinstance(row, dict):
            errors.append(f"{label}: row must be a JSON object")
            continue
        _check_fields(label, row, CROP_FIELDS, errors)

        for field in ("crop_id", "representative_observation_id"):
            if not _is_nonempty_string(row.get(field)):
                errors.append(f"{label}: {field} must be a nonempty string")

        split = row.get("split")
        if not isinstance(split, str) or split not in SPLITS:
            errors.append(
                f"{label}: split must be one of {', '.join(SPLITS)}"
            )

        conflict = row.get("category_conflict")
        category = row.get("category")
        if not isinstance(conflict, bool):
            errors.append(f"{label}: category_conflict must be a boolean")
        elif conflict:
            if category is not None:
                errors.append(
                    f"{label}: category must be null when category_conflict is true"
                )
        else:
            if not isinstance(category, str) or category not in CATEGORIES:
                errors.append(
                    f"{label}: category must be one of {', '.join(CATEGORIES)} "
                    "when category_conflict is false"
                )

        if row.get("label_status") != LABEL_STATUS:
            errors.append(f"{label}: label_status must be {LABEL_STATUS!r}")

        for field in ("crop_width", "crop_height"):
            value = row.get(field)
            if not _is_int(value) or value <= 0:
                errors.append(f"{label}: {field} must be a positive integer")
        crop_records.append((label, row))

    observation_by_id = {}
    for label, row in observation_records:
        observation_id = row.get("observation_id")
        if not _is_nonempty_string(observation_id):
            continue
        if observation_id in observation_by_id:
            first_label = observation_by_id[observation_id][0]
            errors.append(
                f"{label}: duplicate observation_id {observation_id!r} "
                f"(first declared at {first_label})"
            )
        else:
            observation_by_id[observation_id] = (label, row)

    crop_by_id = {}
    for label, row in crop_records:
        crop_id = row.get("crop_id")
        if not _is_nonempty_string(crop_id):
            continue
        if crop_id in crop_by_id:
            first_label = crop_by_id[crop_id][0]
            errors.append(
                f"{label}: duplicate crop_id {crop_id!r} "
                f"(first declared at {first_label})"
            )
        else:
            crop_by_id[crop_id] = (label, row)

    referenced_crop_ids = set()
    for label, row in observation_records:
        crop_id = row.get("crop_id")
        if not _is_nonempty_string(crop_id):
            continue
        referenced_crop_ids.add(crop_id)
        if crop_id not in crop_by_id:
            errors.append(
                f"{label}: dangling observation crop_id {crop_id!r} "
                "has no matching crops row"
            )
        else:
            crop = crop_by_id[crop_id][1]
            _, size = _check_bbox(row)
            if size and (min(size) < 1 or size != (crop.get("crop_width"), crop.get("crop_height"))):
                errors.append(f"{label}: crop dimensions disagree with the truncated bbox")

    for label, row in crop_records:
        crop_id = row.get("crop_id")
        if not _is_nonempty_string(crop_id):
            continue
        if crop_id not in referenced_crop_ids:
            errors.append(
                f"{label}: dangling crop_id {crop_id!r} is not referenced by any observation"
            )
        representative_id = row.get("representative_observation_id")
        if not _is_nonempty_string(representative_id):
            continue
        if representative_id not in observation_by_id:
            errors.append(
                f"{label}: representative_observation_id {representative_id!r} "
                "does not exist in observations"
            )
            continue
        _, representative = observation_by_id[representative_id]
        representative_crop_id = representative.get("crop_id")
        if representative_crop_id != crop_id:
            errors.append(
                f"{label}: mismatched representative_observation_id "
                f"{representative_id!r} belongs to crop {representative_crop_id!r}, "
                f"not {crop_id!r}"
            )
            continue
        bbox_error, dimensions = _check_bbox(representative)
        if bbox_error is None and dimensions is not None:
            expected_width, expected_height = dimensions
            crop_width = row.get("crop_width")
            crop_height = row.get("crop_height")
            if expected_width <= 0 or expected_height <= 0:
                errors.append(
                    f"{label}: representative observation {representative_id!r} "
                    "bbox truncates to an empty crop"
                )
            elif (
                _is_int(crop_width)
                and crop_width > 0
                and _is_int(crop_height)
                and crop_height > 0
                and (crop_width != expected_width or crop_height != expected_height)
            ):
                errors.append(
                    f"{label}: crop dimensions {crop_width}x{crop_height} do not match "
                    f"truncated representative bbox {expected_width}x{expected_height}"
                )

    source_splits = {}
    for _, row in observation_records:
        source_id = row.get("source_id")
        crop_id = row.get("crop_id")
        if not _is_nonempty_string(source_id) or not _is_nonempty_string(crop_id):
            continue
        if crop_id not in crop_by_id:
            continue
        crop_row = crop_by_id[crop_id][1]
        split = crop_row.get("split")
        if not isinstance(split, str) or split not in SPLITS:
            continue
        source_splits.setdefault(source_id, {}).setdefault(split, set()).add(crop_id)

    for source_id in sorted(source_splits):
        by_split = source_splits[source_id]
        if len(by_split) > 1:
            parts = ", ".join(
                f"{split}({len(by_split[split])} crop(s))"
                for split in sorted(by_split)
            )
            errors.append(
                f"split overlap: source_id {source_id!r} appears in multiple splits: {parts}"
            )

    splits_used = set()
    for by_split in source_splits.values():
        splits_used.update(by_split)
    stats = {
        "observations": len(observation_records),
        "crops": len(crop_records),
        "sources": len(source_splits),
        "splits": sorted(splits_used),
    }
    return errors, stats


def validate_dataset(observations, crops):
    """Validate already-parsed row dicts. Return (errors, stats)."""
    observation_items = [
        (f"observations row {index}", row)
        for index, row in enumerate(observations, 1)
    ]
    crop_items = [
        (f"crops row {index}", row) for index, row in enumerate(crops, 1)
    ]
    return _validate_items(observation_items, crop_items)


def validate_files(observations_path, crops_path):
    """Validate two JSONL files. Return (errors, stats)."""
    observation_items, observation_errors = read_jsonl_items(
        observations_path, "observations"
    )
    crop_items, crop_errors = read_jsonl_items(crops_path, "crops")
    semantic_errors, stats = _validate_items(observation_items, crop_items)
    return observation_errors + crop_errors + semantic_errors, stats


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Validate a compatible pair of road-sign annotation JSONL files."
    )
    parser.add_argument("--observations", required=True, help="Path to observations.jsonl")
    parser.add_argument("--crops", required=True, help="Path to crops.jsonl")
    args = parser.parse_args(argv)

    errors, stats = validate_files(args.observations, args.crops)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        print(f"INVALID: {len(errors)} error(s)", file=sys.stderr)
        return 1

    print(
        f"OK: {stats['observations']} observations, {stats['crops']} crops, "
        f"{stats['sources']} sources, {len(stats['splits'])} split(s) "
        f"({', '.join(stats['splits'])})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
