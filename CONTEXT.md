# Road Sign Observations v0.2 · Context

A sign with only the word “AHEAD” can make more sense when a panel above it is visible. A larger window can also add a competing sign, blur the distinction between two exits or reveal background details. Keep the close view and use the target rectangle to identify the intended sign in its surroundings.

## Reproduce the public context table

Download `observations.jsonl` and `crops.jsonl` from [Road Sign Observations](https://huggingface.co/datasets/Gulbantongut/roadsign-observations/tree/main) into `annotations/`. These two tables are unchanged from v0.1. You can generate the third table yourself and optionally check it against a downloaded `context.jsonl`. The following checks only use the Python standard library.

```sh
python3 context_pairs.py annotations --index my-context.jsonl
python3 context_pairs.py annotations --check annotations/context.jsonl
```

The output is deterministic, ordered by crop hash and has one row for each of 8,713 representative observations. Rows retain the original split and point to that specific upload and timestamp. Other sightings of an identical JPEG might show different surroundings. Select by observation ID when working with frames.

## See the images

To try a complete example without source videos, run the synthetic walkthrough in the [README](README.md). Open `pairs/index.html` in your browser. Select **With context** to find the paired example. The six tight-only examples illustrate fallbacks near frame boundaries.

For real observations use a local copy of the matching source frame. Use the [pipeline dependencies](pipeline/requirements.txt) for JPEG reproduction. Here are two independent examples, one with a single local frame and one with a full local export. Choose new output directories.

```sh
python3 context_pairs.py annotations --id img_000005_b0 --frame my-frame.jpg --out pairs
python3 context_pairs.py annotations --export EXPORT_DIR --workers 4 --out road-sign-photos
```

Use the second command with a matching [pipeline export](pipeline/README.md) containing `manifest.jsonl` and the frames it references. It checks each representative ID, crop digest, source, timestamp, frame dimensions, box and frame digest. Rendering decodes each required frame once per file and uses a bounded worker pool. A mismatch aborts the batch before the destination is created. The single-frame path checks the tight JPEG digest but cannot authenticate the rest of a frame. Use the matching stream and decoder.

### Output files

| Path | Contents |
|---|---|
| `tight/<observation_id>.jpg` | Tight JPEG matching the original SHA-256. The fictional example uses PNG. |
| `context/<observation_id>.png` | Optional lossless window of the decoded frame. No resampling, drawn rectangle or inpainting. |
| `pairs.jsonl` | Context rows plus relative filenames and SHA-256 values for the context and the complete input frame. The original `crop_id` identifies the tight file. Context filename and hash are null when the margin is rejected. |
| `index.html` | Offline touch and keyboard viewer. Use **Show target** to overlay the box temporarily. Flags are local. Export them before closing. |

These outputs use local images. Keep the directory separate from your Git checkout. Full frames are not copied into the viewer. The tool does not download or upload anything.

## Geometry

Coordinates are integer pixel bounds in left, top, right, bottom order with the right and bottom excluded. Truncate each source coordinate before measuring the long side. At 2×, add half the original long side to every edge. At 1.5×, add one quarter. Round padding to the nearest integer with ties to even. The multiplier is nominal because of rounding. The image is never scaled.

Reject windows that extend beyond the frame or enter a reserved corner (20% of frame width by 12% of frame height). Try 2× first, then 1.5×. On fallback, `scale` is 1.0 and `status` reports why the last attempt failed. A very small input can give `no_padding`. The public release has 7,499 large windows, 432 smaller windows, 532 edge fallbacks and 250 corner fallbacks. Of the tight crops, 236 reach a reserved corner.

- `view_xyxy` locates the chosen window in the source. `target_xyxy` locates the sign within that window. Add the window origin to the target coordinates to recover the original truncated box.
- `added_neighbors` counts other accepted boxes in the same upload at the same timestamp whose visible fraction crosses from below 50% to at least 50%. In this collection each such timestamp identifies one frame. 900 expanded views have at least one additional labeled neighbor. An unmarked panel may still be visible.
- `tight_corner` is a geometry warning. A corner rule cannot certify the absence of watermarks or personal details. Screenshots and exported images may need separate review. The original licensing and attribution conditions still apply.
- The target inside a lossless PNG can differ slightly from a separately encoded tight JPEG. Compare each against its own source representation. The real source-video pixels are outside the public annotation release.
