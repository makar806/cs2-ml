"""Canonical Windows FP32 V18, exact source frames; no tracking or GT matching."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'detector'
sys.path.insert(0, str(SRC))
import cv2
import numpy as np
import torch
from p2_data import fingerprint
from p2_evaluation import (load_model, observe_full, compact_observation,
    read_cache_reference, backend_info, select, NMS)

THRESHOLD = 0.21126407384872437
WEIGHT_SHA = '8fded5609c51faa1b758c4b06f52d8a7e6a33f10e5677c072a40bc89a20ca677'
WEIGHTS = HERE.parents[2] / 'weights/v18.pt'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def parse_keys(value):
    if value.get('schema_version') != 1:
        raise ValueError('schema_version must equal 1')
    keys = value['frames']
    if not keys or len(set(keys)) != len(keys):
        raise ValueError('Nonempty unique frames required')
    parsed = []
    for key in keys:
        mid, frame = key.split(':')
        if not mid.isdecimal() or not frame.isdecimal() or str(int(mid))+':'+str(int(frame)) != key:
            raise ValueError('Expected canonical match_id:zero_based_frame')
        parsed.append((int(mid), int(frame), key))
    return parsed


def run(request, sources_path, media, device):
    parsed = parse_keys(request)
    sources = {r['match_id']: r for r in read(sources_path)}
    if fingerprint(WEIGHTS) != WEIGHT_SHA:
        raise ValueError('Unexpected V18 weights')
    for mid in sorted({m for m, _, _ in parsed}):
        row = sources[mid]
        path = media / row['file']
        if path.stat().st_size != row['bytes'] or fingerprint(path) != row['sha256']:
            raise ValueError(f'Source hash/size mismatch: {mid}')
    model = load_model(WEIGHTS, device, 'fp32')
    observations = {}
    started = time.perf_counter()
    with torch.inference_mode():
        for mid in sorted({m for m, _, _ in parsed}):
            cap = cv2.VideoCapture(str(media / sources[mid]['file']))
            try:
                if (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (1280,720) or abs(cap.get(cv2.CAP_PROP_FPS)-32) > .01:
                    raise ValueError('Expected 1280x720 at 32 FPS')
                for _, frame, key in sorted((p for p in parsed if p[0] == mid), key=lambda p:p[1]):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, image = cap.read()
                    if not ok:
                        raise ValueError(f'Cannot decode {key}')
                    boxes, scores, aux = observe_full(model, image)
                    row = compact_observation(boxes, scores, aux, [], hashlib.sha256(image.tobytes()).hexdigest())
                    # Match compare-motion-color.py: centers of transformed source
                    # boxes, not the pose head point or raw anchor centers.
                    row['center_xy'] = [[(b[0]+b[2])/2, (b[1]+b[3])/2] for b in row['boxes']]
                    keep = select(row['boxes'], row['scores'], THRESHOLD, post_nms=True)
                    row['detections'] = [dict(box_xyxy=row['boxes'][i], score=row['scores'][i],
                        center_xy=row['center_xy'][i],
                        team_scores=row['aux'][i][:2], head_xy=row['aux'][i][2:4], head_confidence=row['aux'][i][4]) for i in keep]
                    observations[key] = row
                    print(f'{key}: {len(keep)} detections; {len(row["scores"])} canonical survivors', flush=True)
            finally:
                cap.release()
    return dict(schema_version=1, threshold=THRESHOLD, threshold_source='cal_frozen',
        coordinate_system='source pixels, 1280x720, frame index zero based; boxes xyxy; center_xy is bbox midpoint used for experiment; head_xy is auxiliary only',
        aux_columns=['T_score','CT_score','head_x','head_y','head_confidence'],
        selection='all canonical NMS survivors with score >= threshold; no head confidence filter',
        weights=str(WEIGHTS), weights_sha256=WEIGHT_SHA, backend=backend_info(device,'fp32'), nms=NMS,
        code_sha256={p:fingerprint(SRC/p) for p in ('p2_evaluation.py','p2_model.py','protocol.py')},
        sources_manifest=str(sources_path), sources_manifest_sha256=fingerprint(sources_path),
        source_hashes={str(mid):sources[mid]['sha256'] for mid in sorted({m for m,_,_ in parsed})},
        elapsed_inference_decode_seconds=time.perf_counter()-started, observations=observations)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path, default=HERE / 'request.json')
    ap.add_argument('--sources', type=Path, default=HERE / 'media.json')
    ap.add_argument('--media', type=Path, required=True, help='Directory with the MP4 files listed in media.json')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    write(args.output, run(read(args.input), args.sources, args.media, args.device))


if __name__ == '__main__':
    main()
