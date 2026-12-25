#!/usr/bin/env python3
"""Build a deterministic, offline, synthetic road-sign annotation example.

The example reads only fixtures/machine_observations.json, renders original
vector street scenes with Pillow, and writes two JSON Lines manifests plus
human-readable diagnostics and image previews.
"""

import argparse
import hashlib
import io
import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


FRAME_WIDTH = 640
FRAME_HEIGHT = 360
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_FIXTURE = PROJECT_ROOT / "fixtures" / "machine_observations.json"

CATEGORIES = (
    "traffic_rule",
    "route_direction",
    "street_name",
    "public_wayfinding",
)
SPLITS = ("train", "val", "test")
LABEL_STATUS = "machine_unverified"

# Deterministic split assignment keyed by the upstream source-group ID.
# Every observation is normalized to that group before splits are assigned.
SPLIT_BY_SOURCE = {
    "synth_src_northlake": "train",
    "synth_src_beishan": "val",
    "synth_src_orchard": "test",
    "synth_src_quay": "train",
}

# Original stroke-vector glyphs, so the Chinese part needs no installed CJK font.
# Coordinates are normalized to a unit square.
CJK_STROKES = {
    "北": (
        ((0.42, 0.12), (0.42, 0.86)),
        ((0.16, 0.33), (0.42, 0.33)),
        ((0.12, 0.64), (0.42, 0.64)),
        ((0.68, 0.16), (0.68, 0.78)),
        ((0.68, 0.38), (0.88, 0.38)),
        ((0.68, 0.78), (0.86, 0.78)),
        ((0.86, 0.78), (0.90, 0.62)),
    ),
    "山": (
        ((0.50, 0.14), (0.50, 0.82)),
        ((0.22, 0.38), (0.22, 0.82)),
        ((0.78, 0.38), (0.78, 0.82)),
        ((0.12, 0.82), (0.88, 0.82)),
    ),
}

ACCENT_BY_CATEGORY = {
    "street_name": (32, 113, 80),
    "route_direction": (38, 91, 160),
    "traffic_rule": (176, 48, 48),
    "public_wayfinding": (16, 122, 132),
}


def _is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _is_nonempty_string(value):
    return isinstance(value, str) and bool(value.strip())


def validate_sign_text(text):
    """Return (accepted, rejection_reason) for a synthetic sign text."""
    if not isinstance(text, str):
        return False, "not_text"
    stripped = text.strip()
    if not stripped:
        return False, "empty_text"
    if all(ch.isdigit() or ch.isspace() for ch in stripped):
        return False, "digits_only"
    if not any(ch.isalpha() for ch in stripped):
        return False, "no_letters"
    return True, None


def load_fixture(path):
    """Load and sanity-check the synthetic machine-observation fixture."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read synthetic fixture: {exc}")

    if not isinstance(data, dict) or data.get("synthetic_fixture") is not True:
        raise ValueError("fixture must be a JSON object labelled synthetic_fixture=true")
    upstream = data.get("upstream_group_map")
    if not isinstance(upstream, dict) or not upstream:
        raise ValueError("fixture has no upstream_group_map")
    for upload_id, source_id in upstream.items():
        if not _is_nonempty_string(upload_id) or not _is_nonempty_string(source_id):
            raise ValueError("upstream_group_map keys and values must be nonempty strings")
        if source_id not in SPLIT_BY_SOURCE:
            raise ValueError(f"no split policy for source group {source_id!r}")

    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("fixture has no candidates")

    normalized = []
    seen_observation_ids = set()
    source_scene = {}
    for index, candidate in enumerate(candidates, 1):
        label = f"fixture candidate {index}"
        if not isinstance(candidate, dict):
            raise ValueError(f"{label} is not an object")
        if candidate.get("synthetic_fixture") is not True:
            raise ValueError(f"{label} is not labelled synthetic_fixture=true")
        required = (
            "observation_id",
            "upload_id",
            "scene_id",
            "time_sec",
            "bbox_xyxy",
            "text",
            "predicted_categories",
        )
        missing = [field for field in required if field not in candidate]
        if missing:
            raise ValueError(f"{label} is missing {', '.join(missing)}")

        observation_id = candidate["observation_id"]
        upload_id = candidate["upload_id"]
        scene_id = candidate["scene_id"]
        if not _is_nonempty_string(observation_id):
            raise ValueError(f"{label}: observation_id must be a nonempty string")
        if observation_id in seen_observation_ids:
            raise ValueError(f"duplicate fixture observation_id {observation_id!r}")
        seen_observation_ids.add(observation_id)
        if not _is_nonempty_string(upload_id) or upload_id not in upstream:
            raise ValueError(f"{label}: upload_id {upload_id!r} is not in upstream_group_map")
        if not _is_nonempty_string(scene_id):
            raise ValueError(f"{label}: scene_id must be a nonempty string")
        if not _is_number(candidate["time_sec"]) or candidate["time_sec"] < 0:
            raise ValueError(f"{label}: time_sec must be a finite nonnegative number")

        bbox = candidate["bbox_xyxy"]
        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or not all(_is_number(value) and value >= 0 for value in bbox)
        ):
            raise ValueError(f"{label}: bbox_xyxy must contain four finite nonnegative numbers")
        x1, y1, x2, y2 = bbox
        if not (x1 < x2 and y1 < y2 and x2 <= FRAME_WIDTH and y2 <= FRAME_HEIGHT):
            raise ValueError(f"{label}: bbox_xyxy is empty or outside the frame")
        if not isinstance(candidate["text"], str):
            raise ValueError(f"{label}: text must be a string")

        predicted = candidate["predicted_categories"]
        if (
            not isinstance(predicted, list)
            or not predicted
            or any(cat not in CATEGORIES for cat in predicted)
        ):
            raise ValueError(f"{label}: invalid predicted_categories")

        source_id = upstream[upload_id]
        if source_id in source_scene and source_scene[source_id] != scene_id:
            raise ValueError(f"source group {source_id!r} maps to more than one scene")
        source_scene[source_id] = scene_id

        normalized.append(
            {
                "observation_id": observation_id,
                "upload_id": upload_id,
                "source_id": source_id,
                "scene_id": scene_id,
                "time_sec": candidate["time_sec"],
                "bbox_xyxy": list(bbox),
                "text": candidate["text"],
                "predicted_categories": list(predicted),
            }
        )
    return upstream, normalized


def truncate_box(bbox):
    """Convert nonnegative frame coordinates to integer crop bounds by truncation."""
    return tuple(math.trunc(value) for value in bbox)


def encode_png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()


def _load_font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow releases
        return ImageFont.load_default()


def _draw_cjk_glyph(draw, character, left, top, size, fill):
    stroke_width = max(2, int(round(size * 0.10)))
    for (u1, v1), (u2, v2) in CJK_STROKES[character]:
        start = (int(round(left + u1 * size)), int(round(top + v1 * size)))
        end = (int(round(left + u2 * size)), int(round(top + v2 * size)))
        draw.line([start, end], fill=fill, width=stroke_width)


def _draw_centered_latin(draw, box, text, size, fill):
    x1, y1, x2, y2 = box
    font = _load_font(size)
    bounds = draw.textbbox((0, 0), text, font=font)
    text_width = bounds[2] - bounds[0]
    text_height = bounds[3] - bounds[1]
    left = x1 + (x2 - x1 - text_width) // 2 - bounds[0]
    top = y1 + (y2 - y1 - text_height) // 2 - bounds[1]
    draw.text((left, top), text, font=font, fill=fill)


def _draw_mixed_text(draw, box, text, fill):
    x1, y1, x2, y2 = box
    prefix = []
    rest = text
    while rest and rest[0] in CJK_STROKES:
        prefix.append(rest[0])
        rest = rest[1:]
    tail = rest.lstrip()

    cjk_size = 30
    cjk_gap = 4
    space_gap = 6
    font = _load_font(20)
    if tail:
        tail_bounds = draw.textbbox((0, 0), tail, font=font)
        tail_width = tail_bounds[2] - tail_bounds[0]
    else:
        tail_bounds = (0, 0, 0, 0)
        tail_width = 0

    total_width = (
        len(prefix) * cjk_size
        + max(0, len(prefix) - 1) * cjk_gap
        + ((space_gap + tail_width) if tail else 0)
    )
    start_x = x1 + ((x2 - x1) - total_width) // 2
    cjk_top = y1 + ((y2 - y1) - cjk_size) // 2
    for index, character in enumerate(prefix):
        _draw_cjk_glyph(
            draw,
            character,
            start_x + index * (cjk_size + cjk_gap),
            cjk_top,
            cjk_size,
            fill,
        )
    if tail:
        tail_left = (
            start_x
            + len(prefix) * cjk_size
            + max(0, len(prefix) - 1) * cjk_gap
            + space_gap
        )
        tail_height = tail_bounds[3] - tail_bounds[1]
        tail_top = y1 + ((y2 - y1) - tail_height) // 2 - tail_bounds[1]
        draw.text(
            (tail_left - tail_bounds[0], tail_top),
            tail,
            font=font,
            fill=fill,
        )


def _draw_sign_text(draw, box, text, fill):
    if any(character in CJK_STROKES for character in text):
        _draw_mixed_text(draw, box, text, fill)
    else:
        size = 24 if text.isdigit() else 22
        _draw_centered_latin(draw, box, text, size, fill)


def _panel_accent(predicted_categories):
    if not predicted_categories:
        return (88, 88, 88)
    return ACCENT_BY_CATEGORY[predicted_categories[0]]


def _draw_sign(draw, bbox, text, accent):
    x1, y1, x2, y2 = truncate_box(bbox)
    post_x = (x1 + x2) // 2
    draw.rectangle([post_x - 4, y2 - 2, post_x + 4, 300], fill=(72, 76, 80))
    draw.rectangle(
        [x1, y1, x2 - 1, y2 - 1],
        fill=(250, 249, 240),
        outline=(30, 34, 38),
        width=3,
    )
    draw.rectangle(
        [x1 + 6, y1 + 6, x2 - 7, y2 - 7],
        outline=accent,
        width=2,
    )
    _draw_sign_text(draw, (x1 + 10, y1 + 8, x2 - 10, y2 - 8), text, (28, 32, 36))


def draw_scene(scene_id, candidates):
    """Render one original synthetic street scene from vector geometry."""
    image = Image.new("RGB", (FRAME_WIDTH, FRAME_HEIGHT), (176, 208, 228))
    draw = ImageDraw.Draw(image)
    scene_seed = sum(ord(character) for character in scene_id)

    draw.ellipse([520, 28, 584, 92], fill=(246, 229, 176))
    draw.polygon(
        [(0, 224), (108, 176), (238, 212), (382, 164), (514, 202), (640, 176), (640, 232), (0, 232)],
        fill=(150, 178, 156),
    )

    building_colors = [
        (196, 176, 156),
        (166, 174, 178),
        (186, 166, 150),
        (158, 170, 164),
        (202, 184, 154),
        (172, 164, 176),
    ]
    buildings = [
        (24, 84, 112),
        (120, 92, 92),
        (224, 70, 126),
        (308, 86, 100),
        (408, 86, 134),
        (508, 72, 108),
        (590, 44, 120),
    ]
    for index, (left, width, height) in enumerate(buildings):
        extra = (scene_seed + index * 7) % 13
        top = 228 - height - extra
        color = building_colors[(scene_seed + index) % len(building_colors)]
        draw.rectangle([left, top, left + width, 229], fill=color)
        draw.rectangle([left - 4, top - 5, left + width + 4, top + 2], fill=(118, 104, 96))
        for window_x in range(left + 10, left + width - 8, 18):
            for window_y in range(top + 14, 214, 24):
                draw.rectangle(
                    [window_x, window_y, window_x + 7, window_y + 10],
                    fill=(226, 216, 164),
                )

    # Sidewalk, road, and lane markings.
    draw.rectangle([0, 229, FRAME_WIDTH - 1, 270], fill=(208, 205, 192))
    draw.line([(0, 229), (FRAME_WIDTH - 1, 229)], fill=(145, 150, 145), width=2)
    draw.rectangle([0, 270, FRAME_WIDTH - 1, FRAME_HEIGHT - 1], fill=(80, 84, 90))
    draw.line([(0, 271), (FRAME_WIDTH - 1, 271)], fill=(235, 235, 226), width=3)
    for lane_x in range(10, FRAME_WIDTH, 80):
        draw.rectangle([lane_x, 318, lane_x + 40, 324], fill=(228, 208, 128))

    # Two trees, still original geometry.
    for tree_x in (12, 628):
        draw.rectangle([tree_x - 4, 236, tree_x + 4, 287], fill=(98, 76, 58))
        draw.ellipse(
            [tree_x - 24, 196, tree_x + 24, 250],
            fill=(72, 122, 78),
        )

    drawn = set()
    for candidate in candidates:
        key = (tuple(candidate["bbox_xyxy"]), candidate["text"])
        if key in drawn:
            continue
        drawn.add(key)
        _draw_sign(
            draw,
            candidate["bbox_xyxy"],
            candidate["text"],
            _panel_accent(candidate["predicted_categories"]),
        )
    return image


def make_pair_preview(frame, crop_box, crop):
    """Left: source frame with highlighted crop box. Right: the saved crop."""
    canvas = Image.new("RGB", (992, 392), (242, 240, 234))
    highlighted = frame.copy()
    highlight_draw = ImageDraw.Draw(highlighted)
    x1, y1, x2, y2 = crop_box
    highlight_draw.rectangle(
        [x1 - 2, y1 - 2, x2 + 1, y2 + 1],
        outline=(214, 52, 48),
        width=3,
    )
    canvas.paste(highlighted, (16, 16))

    max_width = 300
    max_height = 360
    scale = min(max_width / crop.width, max_height / crop.height)
    preview_width = max(1, int(round(crop.width * scale)))
    preview_height = max(1, int(round(crop.height * scale)))
    resampling = getattr(Image, "Resampling", Image).NEAREST
    scaled = crop.resize((preview_width, preview_height), resampling)
    paste_x = 676 + (max_width - preview_width) // 2
    paste_y = 16 + (max_height - preview_height) // 2
    canvas.paste(scaled, (paste_x, paste_y))

    overlay = ImageDraw.Draw(canvas)
    overlay.line([(668, 16), (668, 376)], fill=(200, 196, 186), width=2)
    overlay.rectangle(
        [paste_x - 1, paste_y - 1, paste_x + preview_width, paste_y + preview_height],
        outline=(45, 45, 45),
        width=2,
    )
    return canvas


def _write_text(path, text):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _jsonl_text(rows):
    return "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows
    )


def _json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def generate(out_dir, fixture_path=None):
    """Generate the synthetic example and return a small summary dict."""
    fixture_path = Path(fixture_path) if fixture_path is not None else DEFAULT_FIXTURE
    upstream, candidates = load_fixture(fixture_path)

    source_candidates = {}
    for candidate in candidates:
        source_candidates.setdefault(candidate["source_id"], []).append(candidate)

    frames = {}
    for source_id in sorted(source_candidates):
        scene_id = source_candidates[source_id][0]["scene_id"]
        frames[source_id] = draw_scene(scene_id, source_candidates[source_id])

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for child in ("frames", "crops", "previews"):
        (out / child).mkdir(exist_ok=True)

    for source_id, frame in frames.items():
        (out / "frames" / f"{source_id}.png").write_bytes(encode_png(frame))

    groups = {}
    observation_rows = []
    rejections = []

    for candidate in candidates:
        accepted, reason = validate_sign_text(candidate["text"])
        if not accepted:
            rejections.append(
                {
                    "synthetic_fixture": True,
                    "observation_id": candidate["observation_id"],
                    "upload_id": candidate["upload_id"],
                    "source_id": candidate["source_id"],
                    "scene_id": candidate["scene_id"],
                    "text": candidate["text"],
                    "reason": reason,
                    "bbox_xyxy": candidate["bbox_xyxy"],
                    "predicted_categories": candidate["predicted_categories"],
                }
            )
            continue

        source_id = candidate["source_id"]
        frame = frames[source_id]
        crop_box = truncate_box(candidate["bbox_xyxy"])
        x1, y1, x2, y2 = crop_box
        if not (0 <= x1 < x2 <= FRAME_WIDTH and 0 <= y1 < y2 <= FRAME_HEIGHT):
            raise ValueError(
                f"{candidate['observation_id']}: truncated crop box outside frame: {crop_box}"
            )
        crop = frame.crop(crop_box)
        crop_png = encode_png(crop)
        crop_id = "synth_crop_" + hashlib.sha256(crop_png).hexdigest()

        group = groups.get(crop_id)
        if group is None:
            group = {
                "crop_id": crop_id,
                "crop_png": crop_png,
                "crop_image": crop,
                "crop_width": crop.width,
                "crop_height": crop.height,
                "observations": [],
                "predicted_categories": set(),
                "texts": set(),
            }
            groups[crop_id] = group
        elif group["crop_png"] != crop_png:
            raise RuntimeError(
                f"crop byte hash collision for {crop_id}; refusing to merge different crops"
            )

        observation_rows.append(
            {
                "observation_id": candidate["observation_id"],
                "crop_id": crop_id,
                "source_id": source_id,
                "time_sec": candidate["time_sec"],
                "frame_width": FRAME_WIDTH,
                "frame_height": FRAME_HEIGHT,
                "bbox_xyxy": candidate["bbox_xyxy"],
            }
        )
        group["observations"].append(
            {
                "observation_id": candidate["observation_id"],
                "source_id": source_id,
                "upload_id": candidate["upload_id"],
                "time_sec": candidate["time_sec"],
                "bbox_xyxy": candidate["bbox_xyxy"],
                "truncated_crop_box_xyxy": list(crop_box),
                "split": SPLIT_BY_SOURCE[source_id],
                "frame_file": f"frames/{source_id}.png",
            }
        )
        group["predicted_categories"].update(candidate["predicted_categories"])
        group["texts"].add(candidate["text"])

    observation_rows.sort(key=lambda row: row["observation_id"])

    crop_rows = []
    report_crops = []
    for group in sorted(
        groups.values(),
        key=lambda item: min(obs["observation_id"] for obs in item["observations"]),
    ):
        observations = sorted(
            group["observations"], key=lambda obs: obs["observation_id"]
        )
        representative = observations[0]
        splits = {obs["split"] for obs in observations}
        if len(splits) != 1:
            raise ValueError(
                f"crop {group['crop_id']} spans multiple splits: {sorted(splits)}"
            )
        split = next(iter(splits))

        predicted_categories = sorted(group["predicted_categories"])
        if len(predicted_categories) == 1:
            category = predicted_categories[0]
            category_conflict = False
        else:
            category = None
            category_conflict = True

        crop_id = group["crop_id"]
        crop_rows.append(
            {
                "crop_id": crop_id,
                "representative_observation_id": representative["observation_id"],
                "split": split,
                "category": category,
                "category_conflict": category_conflict,
                "crop_width": group["crop_width"],
                "crop_height": group["crop_height"],
                "label_status": LABEL_STATUS,
            }
        )

        (out / "crops" / f"{crop_id}.png").write_bytes(group["crop_png"])
        preview = make_pair_preview(
            frames[representative["source_id"]],
            tuple(representative["truncated_crop_box_xyxy"]),
            group["crop_image"],
        )
        (out / "previews" / f"{crop_id}.png").write_bytes(encode_png(preview))

        report_crops.append(
            {
                "crop_id": crop_id,
                "crop_file": f"crops/{crop_id}.png",
                "preview_file": f"previews/{crop_id}.png",
                "representative_observation_id": representative["observation_id"],
                "split": split,
                "category": category,
                "category_conflict": category_conflict,
                "label_status": LABEL_STATUS,
                "crop_width": group["crop_width"],
                "crop_height": group["crop_height"],
                "truncated_crop_box_xyxy": representative["truncated_crop_box_xyxy"],
                "texts": sorted(group["texts"]),
                "predicted_categories": predicted_categories,
                "observations": observations,
            }
        )

    crop_rows.sort(key=lambda row: row["crop_id"])
    rejections.sort(key=lambda row: row["observation_id"])

    report = {
        "synthetic_fixture": True,
        "warning": "Synthetic grouping trace only. This is not a manifest and contains no real data.",
        "description": "Deterministic crop deduplication, representative choice, category resolution, and split assignment.",
        "upstream_group_map": {key: upstream[key] for key in sorted(upstream)},
        "split_by_source": {key: SPLIT_BY_SOURCE[key] for key in sorted(SPLIT_BY_SOURCE)},
        "crops": report_crops,
        "rejections": rejections,
    }
    provenance = {
        "synthetic_fixture": True,
        "dataset_kind": "synthetic_demo_only",
        "warning": "Every frame, sign, machine observation, crop, and preview here is synthetic fixture data. Do not merge this directory into a real annotation manifest.",
        "manifests": ["observations.jsonl", "crops.jsonl"],
        "machine_observations_fixture_from_project_root": "fixtures/machine_observations.json",
        "grouping_report": "grouping_report.json",
        "frames": "frames/<source_id>.png",
        "crops": "crops/<crop_id>.png",
        "previews": "previews/<crop_id>.png (left: source frame with highlighted crop box; right: crop)",
        "note": "The JSONL manifests contain only accepted synthetic rows with exact schema fields; diagnostics stay in this sidecar and grouping_report.json.",
    }

    _write_text(out / "observations.jsonl", _jsonl_text(observation_rows))
    _write_text(out / "crops.jsonl", _jsonl_text(crop_rows))
    _write_text(out / "grouping_report.json", _json_text(report))
    _write_text(out / "PROVENANCE.json", _json_text(provenance))

    rejection_reasons = {}
    for rejection in rejections:
        reason = rejection["reason"]
        rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
    split_counts = {
        split: sum(1 for row in crop_rows if row["split"] == split)
        for split in SPLITS
    }
    return {
        "observations": len(observation_rows),
        "crops": len(crop_rows),
        "sources": len(frames),
        "split_counts": split_counts,
        "rejections": len(rejections),
        "rejection_reasons": rejection_reasons,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate the synthetic road-sign annotation example."
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Directory for generated example manifests, images, and reports.",
    )
    args = parser.parse_args(argv)
    try:
        summary = generate(args.out)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("Synthetic fixture only: no real frames, uploads, model outputs, or annotations were used.")
    print(
        f"Wrote {summary['observations']} observations and {summary['crops']} crops "
        f"from {summary['sources']} synthetic sources."
    )
    print(
        "Crop rows by split: "
        + ", ".join(f"{key}={value}" for key, value in summary["split_counts"].items())
    )
    if summary["rejection_reasons"]:
        print(
            "Rejected candidates: "
            + ", ".join(
                f"{key}={value}"
                for key, value in sorted(summary["rejection_reasons"].items())
            )
        )
    print(f"Output directory: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
