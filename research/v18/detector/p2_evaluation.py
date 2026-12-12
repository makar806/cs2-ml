"""Independent FP32 P2 observations and shared, JSON-safe evaluation contracts.

Frame keys are decimal match_id:frame. Coordinates and head points are source
pixels. Aux columns are T score, CT score, head x, head y, head confidence.
Only canonical NMS survivors (at most 300) and per-GT raw geometry summaries
are cached; no baseline feature/output is accepted by observe_full.
"""
from pathlib import Path
from typing import TypedDict
import hashlib
import json
import math
import numpy as np
from p2_model import canonical_nms, threshold_at_empty_budget

SCHEMA_VERSION = 1
NMS = dict(version='opencv-full-nms-survivors-v1',score_threshold=0.,iou=.7,max_detections=300,weak_disabled=True)

class FrameObservation(TypedDict):
    boxes: list[list[float]]
    scores: list[float]
    aux: list[list[float]]
    post_nms: bool
    raw_geometry: list[dict]
    image_sha256: str

class ObservationReport(TypedDict):
    threshold: float
    case_results: list[dict]
    first_count: int
    episode_count: int
    eligible_two_frames: int
    confirmed_count: int
    censored_cases: list[str]
    empty_fp_boxes: int
    empty_fp_frames: int
    empty_frame_count: int
    positive_fp_boxes: int
    positive_frame_count: int
    geometry: dict
    team: dict
    head: dict
    signature: dict

class PairedReport(TypedDict):
    win_ids: list[str]
    loss_ids: list[str]
    match_ids: list[int]
    delta: float
    ci95: list[float]
    bootstrap_seed: int
    resamples: int


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def observe_full(model, image):
    """One own full forward, exact protocol double resize, source coordinates."""
    from protocol import raw_prediction, boxes_for
    raw,original,ratio,pad=raw_prediction(model,image)
    boxes=boxes_for(raw,original,ratio,pad)/np.float32(1.5)
    boxes[:,[0,2]]+=np.float32(160)
    rows=raw[0].T
    scores=rows[:,6].astype(np.float32,copy=True)
    aux=rows[:,[4,5,7,8,9]].astype(np.float32,copy=True)
    aux[:,2]=(aux[:,2]-pad[0])/ratio/1.5+160
    aux[:,3]=(aux[:,3]-pad[1])/ratio/1.5
    validate_arrays(boxes,scores,aux)
    return boxes,scores,aux


def validate_arrays(boxes,scores,aux=None):
    b=np.asarray(boxes,dtype=np.float32).reshape(-1,4)
    s=np.asarray(scores,dtype=np.float32)
    if s.ndim!=1 or len(b)!=len(s) or not np.isfinite(b).all() or not np.isfinite(s).all() or ((s<0)|(s>1)).any() or (b[:,2:]<b[:,:2]).any():
        raise ValueError('Invalid finite float32 observations')
    if aux is not None:
        a=np.asarray(aux,dtype=np.float32).reshape(-1,5)
        if len(a)!=len(s) or not np.isfinite(a).all() or ((a[:,[0,1,4]]<0)|(a[:,[0,1,4]]>1)).any(): raise ValueError('Invalid auxiliary observations')
    return b,s


def validate_threshold(threshold):
    if not math.isfinite(threshold) or threshold<0 or float(np.float32(threshold))!=threshold:
        raise ValueError('Threshold must be an exact finite nonnegative float32 JSON number')
    return float(threshold)


def select(boxes,scores,threshold,post_nms=False):
    b,s=validate_arrays(boxes,scores); validate_threshold(threshold)
    keep=np.arange(len(s)) if post_nms else canonical_nms(b,s)
    # Widen scores explicitly: NumPy scalar promotion may otherwise cast a
    # float64 nextafter back to float32 and admit a saturated score=1.
    return keep[(s[keep].astype(np.float64)>=threshold)&(s[keep]>0)]


def _rows(row,threshold):
    b,s=validate_arrays(row['boxes'],row['scores'],row.get('aux'))
    keep=select(b,s,threshold,row.get('post_nms',False))
    a=np.asarray(row.get('aux',[[0,0,0,0,0]]*len(s)),np.float32).reshape(-1,5)
    return b[keep],s[keep],a[keep]


def cache_signature(weights:Path,seal:Path,backend:dict,protocol:dict)->dict:
    from p2_data import fingerprint
    here=Path(__file__).parent
    return dict(schema_version=SCHEMA_VERSION,weights_sha256=fingerprint(weights),seal_sha256=fingerprint(seal),
                backend=backend,protocol=protocol,nms=NMS,code_sha256={name:fingerprint(here/name) for name in ('p2_evaluation.py','p2_model.py','protocol.py','compare-p2.py')})


def validate_cache(cache,signature):
    if cache.get('signature')!=signature: raise ValueError('Observation cache signature mismatch')
    if 'observations' in cache and cache.get('observations_sha256')!=digest(cache['observations']): raise ValueError('Observation cache payload mismatch')
    for row in cache.get('observations',{}).values():
        validate_arrays(row['boxes'],row['scores'],row['aux'])
        if row.get('post_nms') is not True or len(row['scores'])>300: raise ValueError('Noncanonical cache')
    return cache


def write_observation_cache(path,cache):
    """Compressed numeric cache in work storage; no pickle/object arrays."""
    path=Path(path); keys=sorted(cache['observations']); offsets=[0]; boxes=[]; scores=[]; aux=[]; metadata=[]
    for key in keys:
        row=cache['observations'][key]; b,s=validate_arrays(row['boxes'],row['scores'],row['aux'])
        if row.get('post_nms') is not True or len(s)>300: raise ValueError('Noncanonical cache')
        boxes.extend(b); scores.extend(s); aux.extend(row['aux']); offsets.append(offsets[-1]+len(s))
        metadata.append(dict(key=key,raw_geometry=row['raw_geometry'],image_sha256=row['image_sha256']))
    header=dict(schema_version=1,signature=cache['signature'],frames=metadata)
    encoded=np.frombuffer(json.dumps(header,sort_keys=True,allow_nan=False).encode(),dtype=np.uint8)
    path.parent.mkdir(parents=True,exist_ok=True); temporary=path.with_suffix(path.suffix+'.tmp')
    try:
        with temporary.open('wb') as stream:
            np.savez_compressed(stream,header=encoded,offsets=np.asarray(offsets,np.int64),boxes=np.asarray(boxes,np.float32).reshape(-1,4),scores=np.asarray(scores,np.float32),aux=np.asarray(aux,np.float32).reshape(-1,5))
        temporary.replace(path)
    finally: temporary.unlink(missing_ok=True)


def read_observation_cache(path,signature):
    with np.load(path,allow_pickle=False) as archive:
        header=json.loads(archive['header'].tobytes().decode()); offsets=archive['offsets']; boxes=archive['boxes']; scores=archive['scores']; aux=archive['aux']
    if header.get('schema_version')!=1 or offsets.dtype!=np.int64 or len(offsets)!=len(header['frames'])+1 or offsets[0]!=0 or offsets[-1]!=len(scores) or (np.diff(offsets)<0).any(): raise ValueError('Invalid cache offsets/header')
    if boxes.dtype!=np.float32 or scores.dtype!=np.float32 or aux.dtype!=np.float32: raise ValueError('Cache precision mismatch')
    validate_arrays(boxes,scores,aux); observations={}
    for index,meta in enumerate(header['frames']):
        start,stop=offsets[index:index+2]; key=meta['key']
        if key in observations: raise ValueError('Duplicate cache frame')
        observations[key]=dict(boxes=boxes[start:stop].tolist(),scores=scores[start:stop].tolist(),aux=aux[start:stop].tolist(),post_nms=True,raw_geometry=meta['raw_geometry'],image_sha256=meta['image_sha256'])
    result=dict(signature=header['signature'],observations=observations,observations_sha256=digest(observations))
    return validate_cache(result,signature)


def cache_reference(path,signature):
    from p2_data import fingerprint
    return dict(format='p2-observations-npz-v1',path=str(Path(path).resolve()),sha256=fingerprint(path),signature_sha256=digest(signature))


def read_cache_reference(reference,signature):
    from p2_data import fingerprint
    path=Path(reference['path'])
    if reference.get('format')!='p2-observations-npz-v1' or reference.get('signature_sha256')!=digest(signature) or fingerprint(path)!=reference.get('sha256'): raise ValueError('Observation cache reference mismatch')
    return read_observation_cache(path,signature)


def calibrate(observations:list,rates:list[float])->dict:
    """Empty-only canonical observations; returns exact float32 thresholds."""
    pairs=[]
    for row in observations:
        if isinstance(row,dict):
            b,s,_=_rows(row,0.); pairs.append((b,s))
        else: pairs.append(row)
    result={}
    for rate in rates:
        threshold=threshold_at_empty_budget(pairs,rate)
        counts=[len(select(b,s,threshold)) for b,s in pairs]
        result[str(float(rate))]=dict(threshold=threshold,fp_boxes=sum(counts),fp_frames=sum(c>0 for c in counts),empty_frame_count=len(pairs),budget=float(rate),weak_disabled=True)
    return result


def ious(boxes,truth):
    boxes=np.asarray(boxes,dtype=np.float32).reshape(-1,4); truth=np.asarray(truth,np.float32)
    inter=np.maximum(0,np.minimum(boxes[:,2:],truth[2:])-np.maximum(boxes[:,:2],truth[:2])).prod(1)
    union=np.maximum(0,boxes[:,2:]-boxes[:,:2]).prod(1)+np.maximum(0,truth[2:]-truth[:2]).prod()-inter
    return np.divide(inter,union,out=np.zeros_like(inter),where=union>0)


def maximum_matching(boxes,scores,players):
    """Deterministic augmenting paths; returns (prediction index, GT index)."""
    boxes,scores=validate_arrays(boxes,scores)
    order=sorted(range(len(scores)),key=lambda i:(-float(scores[i]),i))
    gt=sorted(range(len(players)),key=lambda j:players[j]['id'])
    edges={i:[j for j in gt if ious(boxes[i:i+1],players[j]['box'])[0]>=.30] for i in order}
    assigned={}
    def augment(i,seen):
        for j in edges[i]:
            if j in seen: continue
            seen.add(j)
            if j not in assigned or augment(assigned[j],seen): assigned[j]=i; return True
        return False
    for i in order: augment(i,set())
    return sorted(((i,j) for j,i in assigned.items()),key=lambda pair:order.index(pair[0]))


def compact_observation(boxes,scores,aux,players,image_sha256):
    validate_arrays(boxes,scores,aux)
    boxes=np.asarray(boxes,np.float32).reshape(-1,4); scores=np.asarray(scores,np.float32); aux=np.asarray(aux,np.float32).reshape(-1,5)
    geometry=[dict(player_id=p['id'],best_raw_iou=float(ious(boxes,p['box']).max(initial=0))) for p in players]
    keep=canonical_nms(boxes,scores)
    return dict(boxes=boxes[keep].tolist(),scores=scores[keep].tolist(),aux=aux[keep].tolist(),post_nms=True,raw_geometry=geometry,image_sha256=image_sha256)


def frame_key(mid,frame): return f'{mid}:{frame}'


def score_episodes(observations:dict,annotations:dict,threshold:float)->dict:
    from protocol import associated
    validate_threshold(threshold); cases=[]
    for episode in annotations.get('episodes',[]):
        first,last=episode['first'],episode['last_partial']; accurate={}
        for frame in range(first,last+1):
            boxes,_,_=_rows(observations[frame_key(episode['match_id'],frame)],threshold)
            accurate[frame]=boxes[ious(boxes,episode['boxes_by_frame'][str(frame)])>=.30]
        earliest=next((f for f in range(first,last+1) if len(accurate[f])),None)
        confirmation=next((f for f in range(first+1,last+1) if any(associated(a,b) for a in accurate[f-1] for b in accurate[f])),None)
        cases.append(dict(id=episode['id'],match_id=episode['match_id'],first_hit=bool(len(accurate[first])),
                          earliest_frame=earliest,earliest_delay_frames=None if earliest is None else earliest-first,
                          earliest_delay_ms=None if earliest is None else (earliest-first)*1000/32,
                          confirmation_frame=confirmation,confirmation_delay_frames=None if confirmation is None else confirmation-first,
                          confirmation_delay_ms=None if confirmation is None else (confirmation-first)*1000/32,
                          eligible_two_frames=last>first,censored=episode['censored']))
    return dict(case_results=cases,first_count=sum(c['first_hit'] for c in cases),episode_count=len(cases),
                eligible_two_frames=sum(c['eligible_two_frames'] for c in cases),confirmed_count=sum(c['confirmation_frame'] is not None for c in cases),
                censored_cases=[c['id'] for c in cases if c['censored']])


def score_positive_fp(observations:dict,annotations:dict,threshold:float)->dict:
    fp=frames=tp=gt_count=known=correct=head_count=0; head_error=0.; raw=[]
    for frame in annotations.get('frames',[]):
        players=frame['players']
        if not players: continue
        row=observations[frame_key(frame['match_id'],frame['frame'])]
        boxes,scores,aux=_rows(row,threshold); matched=maximum_matching(boxes,scores,players)
        fp+=len(boxes)-len(matched); frames+=1; tp+=len(matched); gt_count+=len(players)
        if 'raw_geometry' in row: raw.extend(g['best_raw_iou'] for g in row['raw_geometry'])
        else: raw.extend(float(ious(row['boxes'],p['box']).max(initial=0)) for p in players)
        for i,j in matched:
            player=players[j]
            if player.get('team') is not None: known+=1; correct+=int(np.argmax(aux[i,:2])==player['team'])
            if player.get('head') is not None:
                head_count+=1; head_error+=float(np.linalg.norm(aux[i,2:4]-player['head']))
    return dict(positive_fp_boxes=fp,positive_frame_count=frames,
                geometry=dict(visible_tp=tp,visible_gt=gt_count,visible_recall=tp/gt_count if gt_count else None,
                              raw_gt_count=len(raw),raw_iou30_count=sum(x>=.3 for x in raw),raw_recall_iou30=sum(x>=.3 for x in raw)/len(raw) if raw else None,
                              best_raw_iou_mean=float(np.mean(raw)) if raw else None),
                team=dict(known_matched_count=known,correct_count=correct,accuracy=correct/known if known else None),
                head=dict(visible_matched_count=head_count,error_sum_pixels=head_error,mean_error_pixels=head_error/head_count if head_count else None))


def empty_keys(annotations):
    return sorted({frame_key(w['match_id'],f) for w in annotations.get('empty_windows',[]) for f in range(w['start'],w['stop']+1)})


def observation_report(observations,annotations,threshold,signature):
    counts=[len(_rows(observations[k],threshold)[0]) for k in empty_keys(annotations)]
    report=dict(threshold=validate_threshold(threshold),**score_episodes(observations,annotations,threshold),
                empty_fp_boxes=sum(counts),empty_fp_frames=sum(c>0 for c in counts),empty_frame_count=len(counts),
                **score_positive_fp(observations,annotations,threshold),signature=signature)
    return validate_observation_report(report)


def validate_observation_report(report):
    if not set(ObservationReport.__annotations__)<=report.keys(): raise ValueError('Missing ObservationReport fields')
    validate_threshold(report['threshold'])
    for key in ('first_count','episode_count','eligible_two_frames','confirmed_count','empty_fp_boxes','empty_fp_frames','empty_frame_count','positive_fp_boxes','positive_frame_count'):
        if type(report[key]) is not int or report[key]<0: raise ValueError('Invalid report count: '+key)
    cases=report['case_results']
    if len(cases)!=report['episode_count'] or len({c['id'] for c in cases})!=len(cases) or sum(c['first_hit'] for c in cases)!=report['first_count']: raise ValueError('Inconsistent episode counts')
    if any(type(c.get('first_hit')) is not bool or type(c.get('eligible_two_frames')) is not bool or type(c.get('censored')) is not bool or type(c.get('match_id')) is not int for c in cases): raise ValueError('Invalid case schema')
    if report['eligible_two_frames']!=sum(c['eligible_two_frames'] for c in cases) or report['confirmed_count']!=sum(c['confirmation_frame'] is not None for c in cases) or report['censored_cases']!=[c['id'] for c in cases if c['censored']]: raise ValueError('Inconsistent confirmation/censoring counts')
    if report['empty_fp_frames']>report['empty_frame_count'] or report['empty_fp_frames']>report['empty_fp_boxes']: raise ValueError('Inconsistent empty counts')
    geometry,team,head=report['geometry'],report['team'],report['head']
    for key in ('visible_tp','visible_gt','raw_gt_count','raw_iou30_count'):
        if type(geometry.get(key)) is not int or geometry[key]<0: raise ValueError('Invalid geometry denominator')
    if geometry['visible_tp']>geometry['visible_gt'] or geometry['raw_iou30_count']>geometry['raw_gt_count']: raise ValueError('Invalid geometry counts')
    for section,denom,amount in ((team,'known_matched_count','correct_count'),(head,'visible_matched_count',None)):
        if type(section.get(denom)) is not int or section[denom]<0: raise ValueError('Invalid conditional denominator')
        if amount and (type(section.get(amount)) is not int or not 0<=section[amount]<=section[denom]): raise ValueError('Invalid conditional count')
    for section,metric,expected in ((geometry,'visible_recall',geometry['visible_tp']/geometry['visible_gt'] if geometry['visible_gt'] else None),
                                    (geometry,'raw_recall_iou30',geometry['raw_iou30_count']/geometry['raw_gt_count'] if geometry['raw_gt_count'] else None),
                                    (team,'accuracy',team['correct_count']/team['known_matched_count'] if team['known_matched_count'] else None),
                                    (head,'mean_error_pixels',head['error_sum_pixels']/head['visible_matched_count'] if head['visible_matched_count'] else None)):
        if section.get(metric)!=expected: raise ValueError('Inconsistent metric denominator: '+metric)
    json.dumps(report,allow_nan=False)
    return report


def paired_summary(base:dict,candidate:dict,seed:int,resamples:int)->dict:
    if type(resamples) is not int or resamples<1: raise ValueError('Positive bootstrap resamples required')
    a={r['id']:r for r in base['case_results']}; b={r['id']:r for r in candidate['case_results']}
    if not a or a.keys()!=b.keys() or any(a[k]['match_id']!=b[k]['match_id'] for k in a): raise ValueError('Paired cases/matches differ or empty')
    ids=sorted(a); matches=sorted({a[k]['match_id'] for k in ids})
    sums=np.array([sum(int(b[k]['first_hit'])-int(a[k]['first_hit']) for k in ids if a[k]['match_id']==m) for m in matches])
    sizes=np.array([sum(a[k]['match_id']==m for k in ids) for m in matches])
    rng=np.random.default_rng(seed); values=[]
    for _ in range(resamples):
        draws=rng.integers(0,len(matches),len(matches)); values.append(float(sums[draws].sum()/sizes[draws].sum()))
    result=dict(win_ids=[k for k in ids if b[k]['first_hit'] and not a[k]['first_hit']],loss_ids=[k for k in ids if a[k]['first_hit'] and not b[k]['first_hit']],
                match_ids=matches,delta=float(sums.sum()/sizes.sum()),ci95=np.quantile(values,[.025,.975]).tolist(),bootstrap_seed=seed,resamples=resamples)
    return validate_paired_report(result)


def validate_paired_report(report):
    if not set(PairedReport.__annotations__)<=report.keys() or len(report['ci95'])!=2 or report['resamples']<1: raise ValueError('Invalid PairedReport')
    if set(report['win_ids'])&set(report['loss_ids']): raise ValueError('Paired wins/losses overlap')
    if not -1<=report['delta']<=1 or not -1<=report['ci95'][0]<=report['ci95'][1]<=1 or report['match_ids']!=sorted(set(report['match_ids'])): raise ValueError('Invalid paired values')
    json.dumps(report,allow_nan=False); return report


def load_model(weights,device='cuda:0',precision='fp32'):
    import torch
    from ultralytics import YOLO
    if precision!='fp32': raise ValueError('Only FP32 is canonical')
    torch.manual_seed(42); np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    model=YOLO(str(weights),task='pose').model.to(device).float().eval()
    return model


def backend_info(device,precision):
    import torch,cv2,ultralytics,os
    if precision!='fp32': raise ValueError('Only FP32 supported')
    return dict(device=device,precision=precision,torch=str(torch.__version__),numpy=np.__version__,opencv=cv2.__version__,ultralytics=ultralytics.__version__,
                cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),device_name=torch.cuda.get_device_name(device) if device.startswith('cuda') else 'CPU',
                tf32=False,deterministic=True,cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))


def partition(values,split):
    mids={r['match_id'] for r in values['splits']['groups'][split]}; a=values['annotations']
    return dict(schema_version=1,frames=[r for r in a['frames'] if r['match_id'] in mids],episodes=[r for r in a['episodes'] if r['match_id'] in mids],empty_windows=[r for r in a['empty_windows'] if r['match_id'] in mids])


def collect_observations(weights,inputs,values,split,device,precision,media,cache=None):
    """Caller has verified seal; authenticate sources before reading pixels."""
    import cv2
    from p2_data import fingerprint
    annotations=partition(values,split)
    signature=cache_signature(weights,inputs/'seal.json',backend_info(device,precision),dict(protocol=values['protocol'],split=split,
        gt_sha256=fingerprint(inputs/'annotations.json'),sources_sha256=fingerprint(inputs/'sources.json')))
    if cache is not None and cache.is_file():
        saved=read_observation_cache(cache,signature)
        if set(saved['observations'])!={frame_key(r['match_id'],r['frame']) for r in annotations['frames']}: raise ValueError('Cache frame set mismatch')
        return saved
    sources={r['match_id']:r for r in values['sources']}; observations={}
    for mid in sorted({r['match_id'] for r in annotations['frames']}):
        source=sources[mid]; path=media/source['file']
        if not path.is_file() or path.stat().st_size!=source['bytes'] or fingerprint(path)!=source['sha256']: raise ValueError('Media hash mismatch')
    model=load_model(weights,device,precision)
    for mid in sorted({r['match_id'] for r in annotations['frames']}):
        cap=cv2.VideoCapture(str(media/sources[mid]['file']))
        try:
            if int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))!=1280 or int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))!=720 or abs(cap.get(cv2.CAP_PROP_FPS)-32)>.01: raise ValueError('Media geometry/fps mismatch')
            for frame in sorted((r for r in annotations['frames'] if r['match_id']==mid),key=lambda r:r['frame']):
                cap.set(cv2.CAP_PROP_POS_FRAMES,frame['frame']); ok,image=cap.read()
                if not ok: raise ValueError('Missing source frame')
                boxes,scores,aux=observe_full(model,image)
                observations[frame_key(mid,frame['frame'])]=compact_observation(boxes,scores,aux,frame['players'],hashlib.sha256(image.tobytes()).hexdigest())
        finally: cap.release()
    result=dict(schema_version=1,signature=signature,observations=observations,observations_sha256=digest(observations))
    if cache is not None:
        write_observation_cache(cache,result)
    return result
