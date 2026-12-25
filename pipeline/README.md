# From local candidate boxes to release tables

This stage starts **after** frame sampling and candidate detection. The inputs are paired frames and candidate crops plus detection boxes, source offsets and first-pass OCR. No credentials, downloader, media, trained weights or real review decisions are included.

## Rehearse the private export

Use a separate environment for the screening dependencies. The reference run used Python 3.12. From the repository root run

```sh
python3.12 -m venv .venv-pipeline
.venv-pipeline/bin/python -m pip install -r pipeline/requirements.txt
.venv-pipeline/bin/python pipeline/replay.py --out replay
```

The replay builds one fictional input from the demo. It invokes the production index, proposal ranking, private export, release builder and JPEG checker. It supplies synthetic predictions in the two model caches. Open the printed `review.html` locally to compare the full frame, proposed box and crop. All replay outputs are disposable and separate from the real release.

## Supply local inputs

Use only trusted local files and a fresh work directory for each source collection. The replay writes a complete small example under `replay/input/`. A new input root needs the following layout.

| Path under input | Contents |
|---|---|
| `data/dataset/annotations.json` | One compact object per line in a JSON array with the brackets on separate lines. Each object has image, time_sec, width, height and signs. |
| `data/_annotations_with_source_backup.bak` | The same rows in the same order. The original image name contains a Bilibili ID delimited by non-alphanumerics. Time, boxes and OCR text must agree. |
| `data/dataset/images/img_000001.jpg` | Unique frame name per timestamp. Use the pattern `img_<digits>.jpg` throughout. |
| `data/dataset/crops/` | Unique JPEG files for each candidate, cut by truncating each box coordinate and slicing the decoded frame. |
| `data/frames/frames.jsonl` | Optional metadata with `vid` and `title` for local review. |

`image` and each sign's `crop_file` are relative to `data/dataset/`. A sign also needs `bbox_xyxy`, `det_conf` and `ocr_text`. Optional `ocr` items have `conf`. Supply original-resolution coordinates in pixels with top-left origin. Bounds on the right and bottom are exclusive.

## Screen and review

The live screen expects a locally installed vision-capable Ollama model on loopback port 11434. The second OCR check requires macOS, Swift and Vision. The replay works without those services. With the pipeline environment activated, run

```sh
python pipeline/road_sign_factory.py index --original input --workdir work
python pipeline/road_sign_factory.py propose --workdir work
python pipeline/road_sign_factory.py screen --workdir work --model gemma4:12b --limit 16
python pipeline/road_sign_factory.py verify --workdir work
python pipeline/road_sign_factory.py export --workdir work
```

Inspect the printed export directory. The paired viewer `review.html` supports local marking and JSON export. Store decisions separately. Apply only adjudicated exclusions to `work/qa_exclusions.jsonl`, one object with a unique `proposal_id` per line. Review files are private. Repeat screening with `--limit 0` for all remaining proposals, then repeat verify and export. Use a local model that processes images on-device. Keep inputs, intermediate results and private exports out of version control.

For the optional Chinese-first recognition pass, replace `EXPORT_DIR` with the first private export directory. The supplied stage root must contain `crops/` with the same filenames.

```sh
python pipeline/verify_chinese_ocr.py --workdir work --export EXPORT_DIR --stage-root input/data/dataset
python pipeline/road_sign_factory.py export --workdir work
```

## What the filters do

1. The primary path needs at least two Unicode letters and a short side of at least 24 px. Rescue candidates need a short side of at least 60 px and detector confidence of at least 0.35.
2. Within each upload, proposals up to eight seconds apart can group by text similarity or difference hash. The quality score rewards area, sharpness and detector/OCR confidence and penalizes frame-edge crops. This early grouping can merge separate same-text panels. The offline demonstration illustrates the desired outcome for such panels. It does not measure the production merge rate.
3. The model sees both crop and context. Keep complete, legible, traffic-related signs with at least one Unicode letter in the transcription. Require at least three letters independently recognized by Vision. Discard edge contacts and adjudicated exclusions. These heuristics can reject short Chinese names and retain false positives.
4. Group nearby repeats again within 15 seconds using predicted category, text, position and appearance. Require overlapping boxes for same-frame matches at this stage. Group sources connected by visually similar signs before allocating splits by approximate 80/10/10 row counts. The later Chinese-first pass adds evidence only.
5. The release builder projects accepted records into a fixed schema. It keeps each occurrence and uses the first sorted observation ID as the representative of a repeated digest. Conflicting categories yield a null label.

## Export and verify

```sh
python build_release.py EXPORT_DIR/manifest.jsonl --out annotations
python validate.py --observations annotations/observations.jsonl --crops annotations/crops.jsonl
```

Use `--same-source FIRST SECOND` to put a known reupload in the first source's split. Conflicting assignments or split crossings fail validation. For the original private v9 manifest only, `--frozen-v01` pins its SHA-256, the known pair of uploads and the expected release counts. It cannot be used to regenerate the collection from public data alone.

The distributed factory keeps the production decision rules. Its default input directory is portable, frames are copied, obsolete review migration logic is removed and redundant private reports are omitted. New model runs may produce different predictions. Check the generated records and your distribution rights before sharing results.
