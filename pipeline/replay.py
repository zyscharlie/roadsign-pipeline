"""Run the production indexing, proposal and export stages on synthetic inputs."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import road_sign_factory as factory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_release
import demo
from inspect_sign import read, check


def replay(out):
    out.mkdir(parents=True, exist_ok=False)
    example = out/"synthetic"
    demo.generate(example)
    original, work = out/"input", out/"work"
    data = original/"data"/"dataset"
    (data/"images").mkdir(parents=True)
    (data/"crops").mkdir()
    # A fictional BV-shaped source ID exercises the legacy parser locally.
    bvid = "BVDEMO000001"
    obs = next(r for r in read(example) if r["source_id"] == "synth_src_beishan")
    image = cv2.imread(str(example/"frames"/(obs["source_id"]+".png")))
    frame = "images/img_000001.jpg"
    crop = "crops/panel.jpg"
    cv2.imwrite(str(data/frame), image)
    x1, y1, x2, y2 = map(int, obs["bbox_xyxy"])
    cv2.imwrite(str(data/crop), cv2.imread(str(data/frame))[y1:y2, x1:x2])
    panel = dict(bbox_xyxy=obs["bbox_xyxy"], crop_file=crop, det_conf=0.99,
                 ocr_text="北山 Beishan", ocr=[dict(conf=0.95)])
    public = dict(image=frame, width=image.shape[1], height=image.shape[0],
                  time_sec=obs["time_sec"], signs=[panel])
    source = dict(public, image=bvid+"_frame.jpg")
    for path, row in [(data/"annotations.json", public),
                      (original/"data"/"_annotations_with_source_backup.bak", source)]:
        path.write_text("[\n"+json.dumps(row)+"\n]\n", encoding="utf-8")
    args = factory.parser().parse_args(["index", "--original", str(original),
                                        "--workdir", str(work)])
    factory.index_candidates(args)
    factory.propose(args)
    proposal, = factory.jsonl(work/"proposals.jsonl")
    # Stand in for a local model and macOS Vision. No inference or requests.
    screen = dict(road_sign="yes", text_readable="yes", crop_complete="yes",
                  category="street_name", transcription=panel["ocr_text"], reason="synthetic")
    factory.save_jsonl(work/"screen.jsonl", [
        dict(proposal, screen=screen, screen_model="fixture", prompt_version="fixture")])
    factory.save_jsonl(work/"vision.jsonl", [dict(path=proposal["crop"], strings=["北山", "Beishan"])])
    export = Path(factory.export(args)["export_dir"])
    stats = build_release.build(export/"manifest.jsonl", out/"annotations")
    row, = read(out/"annotations")
    if not check(row, export/"frames"/"img_000001.jpg")[1]:
        raise ValueError("crop bytes differ")
    print("Synthetic replay complete. JPEG digest matches.", stats)
    print("Local paired review:", export/"review.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    replay(parser.parse_args().out)
