"""Paired, pre-registered center-in-polygon evaluation; no inference is run."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

V18_THRESHOLD = 0.21126407384872437
V18_WEIGHT_SHA = '8fded5609c51faa1b758c4b06f52d8a7e6a33f10e5677c072a40bc89a20ca677'

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def require(ok, message):
    if not ok:
        raise ValueError(message)

def inside(point, polygon):
    x, y = point
    odd = False
    for (ax, ay), (bx, by) in zip(polygon, polygon[1:] + polygon[:1]):
        cross = (x-ax)*(by-ay)-(y-ay)*(bx-ax)
        if abs(cross) < 1e-7 and min(ax,bx)-1e-7 <= x <= max(ax,bx)+1e-7 and min(ay,by)-1e-7 <= y <= max(ay,by)+1e-7:
            return True
        if (ay > y) != (by > y) and x < (bx-ax)*(y-ay)/(by-ay)+ax:
            odd = not odd
    return odd

def selected(run, key, threshold, candidate_points=None):
    o = run['observations'][key]
    require(o.get('post_nms') is True, f'{key}: expected post-NMS survivors')
    boxes, scores, points, detections = (o[k] for k in ('boxes','scores','center_xy','detections'))
    require(len(boxes)==len(scores)==len(points), f'{key}: inconsistent survivor arrays')
    chosen = []
    for box, score, point in zip(boxes, scores, points):
        require(len(box)==4 and len(point)==2 and all(math.isfinite(x) for x in box+point+[score]), f'{key}: malformed detection')
        require(box[0] <= box[2] and box[1] <= box[3], f'{key}: malformed box')
        require(point == [(box[0]+box[2])/2, (box[1]+box[3])/2], f'{key}: point is not bbox midpoint')
        if score >= threshold:
            chosen.append((box, score, point))
    require(len(detections)==len(chosen), f'{key}: threshold selection mismatch')
    for d, (box, score, point) in zip(detections, chosen):
        require(d['box_xyxy']==box and d['score']==score and d['center_xy']==point, f'{key}: inconsistent frozen detection')
    if candidate_points is None:
        return [point for _, _, point in chosen]
    require(len(candidate_points)==len(boxes), f'{key}: one candidate point per frozen survivor required')
    for pt in candidate_points:
        require(isinstance(pt,list) and len(pt)==2 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in pt), f'{key}: invalid candidate point')
    return [pt for pt, score in zip(candidate_points, scores) if score >= threshold]

def evaluate(annotations, baseline, candidate, registration):
    require(registration['v18_threshold']==V18_THRESHOLD and baseline['threshold']==V18_THRESHOLD, 'V18 threshold mismatch')
    require(baseline['weights_sha256']==V18_WEIGHT_SHA, 'V18 weight mismatch')
    require(registration['candidate_threshold']==V18_THRESHOLD, 'candidate must use the same frozen threshold')
    require(candidate['threshold']==V18_THRESHOLD, 'candidate threshold mismatch')
    for name in ('train','dev','revealed30'):
        b = registration['exclusions'][name]
        require(b['match_ids'] and b['provenance'], f'{name}: exclusion list and provenance required')
        require(len(set(map(str,b['match_ids'])))==len(b['match_ids']), f'{name}: duplicate exclusion IDs')
    blocked = {str(mid) for b in registration['exclusions'].values() for mid in b['match_ids']}
    episodes = annotations['episodes']
    ids = [str(e['match_id']) for e in episodes]
    require(len(ids)==30 and len(set(ids))==30, 'exactly 30 unique matches required')
    require(not (set(ids)&blocked), f"match overlap: {sorted(set(ids)&blocked)}")
    require(annotations['threshold']==V18_THRESHOLD, 'annotation threshold mismatch')
    needed = set()
    for e in episodes:
        mid=str(e['match_id']); first=e['first']; lo=e['earliest_deadline']; hi=e['latest_deadline']
        empty=e['empty_frames']; polys=e['polygons']
        require(len(empty)>=5 and len(empty)==len(set(empty)), f'{mid}: need >=5 distinct empty frames')
        require(isinstance(first,int) and first>=0 and all(isinstance(f,int) and f>=0 for f in empty), f'{mid}: invalid frame')
        require((lo is None and hi is None) or (isinstance(lo,int) and isinstance(hi,int) and first<=lo<=hi), f'{mid}: invalid deadline')
        pframes={int(f) for f in polys}
        require(len(pframes)==len(polys), f'{mid}: duplicate polygon frames')
        uncertain=set(e.get('uncertain_body_frames',[])); incomplete=set(e.get('incomplete_mask_frames',[])); possible=set(e.get('possible_early',[]))
        for f, shapes in polys.items():
            require(shapes, f'{mid}:{f}: empty polygon list')
            for p in shapes:
                require(len(p)>=3 and all(len(xy)==2 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in xy) and 0<=xy[0]<=1280 and 0<=xy[1]<=720 for xy in p), f'{mid}:{f}: invalid polygon')
        require(not(set(empty)&(pframes|possible|incomplete)), f'{mid}: empty and positive/uncertain frame overlap')
        require(uncertain <= pframes and incomplete <= pframes, f'{mid}: uncertain/incomplete masks require polygons')
        if hi is not None:
            require(set(range(first,hi+1)) <= pframes|possible, f'{mid}: incomplete deadline coverage')
        frames=pframes|possible|incomplete|set(empty)
        needed.update(f'{mid}:{f}' for f in frames)
    require(set(baseline['observations'])==needed and set(candidate['points'])==needed, 'frozen detections and candidate points must cover exactly the same requested frames')
    for key in needed:
        require(baseline['observations'][key].get('image_sha256'), f'{key}: missing image hash')
    results=[]
    for e in episodes:
        mid=str(e['match_id']); lo=e['earliest_deadline']; hi=e['latest_deadline']
        per={}
        for name in ('v18','candidate'):
            points={int(k.split(':')[1]):selected(baseline,k,V18_THRESHOLD, None if name=='v18' else candidate['points'][k]) for k in needed if k.startswith(mid+':')}
            uncertain=set(e.get('uncertain_body_frames',[])); incomplete=set(e.get('incomplete_mask_frames',[])); possible=set(e.get('possible_early',[]))
            hits=[]; certain=[]
            for fs,polys in e['polygons'].items():
                f=int(fs)
                if any(any(inside(p,poly) for poly in polys) for p in points[f]):
                    hits.append(f)
                    if f not in uncertain and f not in incomplete: certain.append(f)
            certain_hit=min(certain,default=None)
            regions = e.get('possible_early_regions', {})
            def plausible(f):
                if str(f) not in regions:
                    return bool(points[f])
                x1,y1,x2,y2 = regions[str(f)]
                return any(x1 <= x <= x2 and y1 <= y <= y2 for x,y in points[f])
            ambiguous=any(plausible(f) for f in possible|incomplete if hi is None or f<=hi)
            verdict=('unmeasurable' if hi is None else 'hit' if certain_hit is not None and certain_hit<=lo else 'ambiguous' if any(f<=hi for f in hits) or ambiguous else 'miss')
            counts=[len(points[f]) for f in e['empty_frames']]
            per[name]={'verdict':verdict,'first_hit':certain_hit,'fp_frames':sum(n>0 for n in counts),'fp_boxes':sum(counts),'empty_frames':len(counts)}
        results.append({'match_id':mid,**per})
    return {'episodes':results,'summary':{name:{'verdicts':dict(Counter(r[name]['verdict'] for r in results)), 'fp_frames':sum(r[name]['fp_frames'] for r in results), 'fp_boxes':sum(r[name]['fp_boxes'] for r in results), 'empty_frames':sum(r[name]['empty_frames'] for r in results)} for name in ('v18','candidate')},'paired_verdicts':dict(Counter(r['v18']['verdict']+'->'+r['candidate']['verdict'] for r in results))}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--annotations',required=True); p.add_argument('--v18',required=True); p.add_argument('--candidate',required=True); p.add_argument('--registration',required=True); p.add_argument('--output',required=True)
    a=p.parse_args(); paths={k:getattr(a,k) for k in ('annotations','v18','candidate','registration')}
    require(not Path(a.output).exists(), 'output already exists')
    data={k:read(v) for k,v in paths.items()}
    require(data['candidate'].get('v18_sha256')==digest(a.v18), 'candidate points not bound to this frozen V18 artifact')
    result=evaluate(data['annotations'],data['v18'],data['candidate'],data['registration'])
    result['input_sha256']={k:digest(v) for k,v in paths.items()}
    with open(a.output,'x',encoding='utf-8') as f: json.dump(result,f,ensure_ascii=False,indent=2); f.write('\n')

if __name__=='__main__': main()

