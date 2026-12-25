"""Rerun local Vision OCR with Chinese first for CJK-candidate source videos.

This only appends machine observations to vision_zh.jsonl; export separately.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

from PIL import Image


BASE=Path(__file__).resolve().parent
CJK=re.compile('[\u4e00-\u9fff]')


def rows(path: Path):
    if path.exists():
        for line in path.open(encoding='utf-8'):
            if line.strip():
                yield json.loads(line)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir',type=Path,required=True)
    parser.add_argument('--export',type=Path,required=True)
    parser.add_argument('--stage-root',type=Path,required=True)
    parser.add_argument('--sdk',type=Path,default=None)
    args=parser.parse_args()
    work=args.workdir.resolve()
    manifest=list(rows(args.export/'manifest.jsonl'))
    sources={row['source_id'] for row in manifest if
             CJK.search(row['original_ocr_text']) or
             CJK.search(row['model_transcription']) or
             CJK.search(Path(row['source_crop']).stem)}
    output=work/'vision_zh.jsonl'
    previous=list(rows(output))
    seen={row['path'] for row in previous}
    selected=[row for row in manifest if row['source_id'] in sources and
              row['source_crop'] not in seen]
    if not selected:
        print(json.dumps({'new':0,'total':len(previous)}))
        return
    with tempfile.TemporaryDirectory(prefix='roadsign-vision-zh-') as temporary:
        temp=Path(temporary)
        mapping=[]
        with (temp/'manifest.jsonl').open('w',encoding='utf-8') as file:
            for row in selected:
                source=args.stage_root/'crops'/Path(row['source_crop']).name
                with Image.open(source) as image:
                    scale=max(1,math.ceil(128/min(image.size)))
                    if scale>1:
                        target=temp/(row['proposal_id']+'.png')
                        image.convert('RGB').resize(
                            (image.width*scale,image.height*scale),
                            Image.Resampling.LANCZOS).save(target)
                    else:
                        target=source.resolve()
                file.write(json.dumps({'crop':str(target)},ensure_ascii=False)+'\n')
                mapping.append((row,target,scale))
        environment=os.environ.copy()
        if args.sdk:
            environment['SDKROOT']=str(args.sdk)
        subprocess.run(['swift','-module-cache-path',str(temp/'swift-cache'),
                        str(BASE/'vision_ocr.swift'),'--manifest',str(temp/'manifest.jsonl'),
                        '--languages','zh-Hans,en-US','--output',str(temp/'results.jsonl')],
                       check=True,env=environment)
        recognized=list(rows(temp/'results.jsonl'))
        if len(recognized)!=len(mapping):
            raise RuntimeError('Vision OCR row count differs from input')
        new=[]
        for (source,path,scale),result in zip(mapping,recognized):
            if result['path']!=str(path) or result.get('error'):
                raise RuntimeError(f"Vision OCR failed for {source['proposal_id']}: {result.get('error')}")
            new.append({'path':source['source_crop'],'proposal_id':source['proposal_id'],
                        'engine':'macos_vision','languages':['zh-Hans','en-US'],
                        'upscale_factor':scale,'strings':result['strings'],
                        'confidences':result['confidences'],
                        'boxes_normalized_xywh':result['boxes_normalized_xywh'],
                        'error':None})
    staging=output.with_suffix('.jsonl.tmp')
    with staging.open('w',encoding='utf-8') as file:
        for row in previous+new:
            file.write(json.dumps(row,ensure_ascii=False)+'\n')
    staging.replace(output)
    print(json.dumps({'new':len(new),'total':len(previous)+len(new)}))


if __name__=='__main__':
    main()
