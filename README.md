# Road Sign Pipeline

Trace a proposed sign from a frame to a crop, keep every recorded sighting of a repeated JPEG and check the result before sharing annotations. This repository includes an offline example, the local screening pipeline, a release builder and a validator.

[Road Sign Observations](https://huggingface.co/datasets/Gulbantongut/roadsign-observations) has **8,747 observations → 8,713 distinct crop hashes → 461 source uploads**. It contains machine-generated boxes and weak categories. Real imagery, text predictions and reviewer notes stay outside the public release.

![Fictional Beishan street scene and its extracted bilingual sign](demo-preview.png)

*An entirely synthetic frame on the left and its crop on the right. The example draws both Chinese glyphs with vector strokes.*

## New in v0.2 · Paired views

Keep the original sign at its native size and see more of the street around it. The [context table](https://huggingface.co/datasets/Gulbantongut/roadsign-observations) uses one row per distinct crop hash. Across 8,713 targets, 7,499 fit a 2× view and another 432 fit a 1.5× view. The remaining 782 keep just the tight crop. These counts describe geometric fit. The wider view can add a lane arrow, another sign or irrelevant background. It cannot restore unreadable text.

Run the following after installing Pillow to try the complete local workflow on fictional pictures.

```sh
python3 demo.py --out example
python3 context_pairs.py example --out pairs
```

Open `pairs/index.html` in a browser. The viewer supports touch navigation, ID search, a target outline and a JSON export of flagged items. The demo has one expanded view and six tight-only examples. Flags remain in memory until you leave the page. Export them before closing. [See the full guide](CONTEXT.md) for the three-table index and batch export.

## Try it offline

Use Python 3.9 or later. After installing Pillow, the example runs without a network connection, model weights, videos or a system CJK font.

```sh
python3 -m pip install -r requirements.txt
python3 demo.py --out example
python3 validate.py --observations example/observations.jsonl --crops example/crops.jsonl
python3 inspect_sign.py example synth_obs_beishan_primary_1 --frame example/frames/synth_src_beishan.png
python3 -m unittest discover -s tests -v
```

Open `example/previews/` to compare full frames and crops. The expected result is **9 observations, 7 crop hashes, 4 synthetic source groups**. Check `example/grouping_report.json` for a digits-only rejection, two disjoint panels with matching words, a reupload and a conflicting prediction. The synthetic example starts with fixture predictions. It runs no recognition model. The demo uses PNG hashes with a `synth_crop_` prefix and maps two mock uploads to one source group. The published annotations use individual upload IDs and unprefixed JPEG hashes.

The example was checked with Python 3.9.6 and Pillow 11.3.0. Different rendering or encoding libraries can change file hashes. Tests check determinism within the environment and detect broken joins, leakage, extra fields, invalid geometry and incompatible dimensions, including on nonrepresentative sightings.

## Use the real index

Put the original observations and crops JSONL files in `annotations/`. These commands require only the Python standard library.

```sh
python3 validate.py --observations annotations/observations.jsonl --crops annotations/crops.jsonl
python3 inspect_sign.py annotations img_000005_b0
```

The first observation points to a 1920 × 1080 frame at 670.8 s. Its box yields a 93 × 139 crop. With an authorized local frame and OpenCV installed, use the following command to reconstruct the JPEG and compare its SHA-256 with `crop_id`.

```sh
python3 inspect_sign.py annotations img_000005_b0 --frame my-frame.jpg --out my-crop.jpg
```

A digest mismatch exits with a nonzero code. The requested output file is kept for comparison. An alternate stream, frame, scaling operation or encoder can change the digest. This project does not download videos.

Use `from inspect_sign import read` and iterate over `read(Path("annotations"))` to join observations to crops. Keep `observation_id == representative_observation_id` if you need one row per encoded crop. For a source audit, keep all sightings. `category_conflict` indicates three groups where the category was left null. There are no human-verified OCR labels, complete scene labels or known negatives.

## Run the production stages

The [runbook](pipeline/README.md) explains how to supply your own candidate boxes, use a local model, review results and export two narrow tables. The production replay tests the actual indexing and export code on a fictional frame. It uses a separate Python environment with OpenCV.

`build_release.py` takes an accepted private v9 manifest and writes only the public fields into a **new** directory. It checks source, frame, visual and digest groups before export. `validate.py` checks public schemas, joins, coordinates, dimensions and source separation. It cannot infer unrecorded relationships between uploads. Anyone with both public tables can run validation. Full regeneration requires the original private inputs.

## Terms

[MIT](LICENSE) covers the code, documentation and synthetic demo. [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) covers the contributor's rights in the separate annotation collection. No rights in third-party footage are granted. For corrections or removal requests, open an issue with the public observation or source ID and a short explanation. Omit personal details and imagery.
