"""Adapt PointLocalizer's detection contract to paired.py without changing V18 survivors."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from paired import V18_THRESHOLD, selected

def adapt_frame(observation, bgr, localizer):
    import numpy as np
    if hashlib.sha256(bgr.tobytes()).hexdigest()!=observation['image_sha256']:
        raise ValueError('decoded frame hash mismatch')
    wrapper={'observations':{'frame':observation}}
    selected(wrapper,'frame',V18_THRESHOLD)
    detections=observation['detections']
    original=copy.deepcopy(detections)
    result=localizer.predict_detections(bgr,copy.deepcopy(detections))
    if len(result)!=len(original): raise ValueError('candidate changed detection count')
    for before,after in zip(original,result):
        if any(after.get(k)!=v for k,v in before.items()): raise ValueError('candidate changed a frozen detection or order')
        pt=after.get('point_xy')
        if not isinstance(pt,list) or len(pt)!=2 or not np.isfinite(pt).all(): raise ValueError('invalid candidate point')
    it=iter(result);points=[]
    for score,pt in zip(observation['scores'],observation['center_xy']):
        points.append(next(it)['point_xy'] if score>=V18_THRESHOLD else pt)
    return points

def main():
    import sys
    import cv2
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'model'))
    from point_runtime import PointLocalizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v18', type=Path, required=True)
    parser.add_argument('--sources', type=Path, required=True,
                        help='Map of match IDs to MP4 paths, or media.json with --media')
    parser.add_argument('--media', type=Path, help='Directory containing videos listed in media.json')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', required=True)
    a = parser.parse_args()
    run = json.loads(a.v18.read_text(encoding='utf-8-sig'))
    sources = json.loads(a.sources.read_text(encoding='utf-8-sig'))
    if a.media is not None:
        sources = {str(row['match_id']): str(a.media / row['file']) for row in sources}
    if run['threshold']!=V18_THRESHOLD: raise ValueError('threshold mismatch')
    model=PointLocalizer(a.checkpoint,a.device); cap=None; current_mid=None; points={}
    try:
        for key,o in run['observations'].items():
            mid,frame=key.split(':')
            if mid != current_mid:
                if cap is not None: cap.release()
                cap=cv2.VideoCapture(str(sources[mid]))
                current_mid=mid
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(frame));ok,bgr=cap.read()
            if not ok: raise ValueError(f'cannot decode {key}')
            points[key]=adapt_frame(o,bgr,model)
    finally:
        if cap is not None:cap.release()
    output={'threshold':V18_THRESHOLD,'points':points,'v18_sha256':hashlib.sha256(Path(a.v18).read_bytes()).hexdigest(),'checkpoint_sha256':model.checkpoint_sha256}
    with open(a.output,'x',encoding='utf-8') as f:json.dump(output,f,indent=2);f.write('\n')

if __name__=='__main__':main()
