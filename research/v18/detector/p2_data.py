"""Deterministic P2 provenance, catalogue collection and exact-source replay."""
import argparse
from collections import defaultdict, deque
from hashlib import sha256
import json
import math
import os
import tempfile
import time
from pathlib import Path
import re
import runpy
from typing import TypedDict
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
API = 'https://huggingface.co/api/datasets/blanchon/opencs2_dataset/tree/main/'
BASE = 'https://huggingface.co/datasets/blanchon/opencs2_dataset/resolve/main/'
SPLITS = ('train','development','calibration','final')

class SourceRecord(TypedDict):
    match_id: int
    map: str
    url: str
    file: str
    bytes: int
    sha256: str

class ExclusionRecord(TypedDict):
    source_path: str
    source_sha256: str
    extracted_ids: list[int]
    limitations: list[str]

class SplitManifest(TypedDict):
    schema_version: int
    seed: str
    groups: dict[str,list[dict]]

class SealManifest(TypedDict):
    schema_version: int
    files: dict[str,str]
    full_window_coverage: bool
    sealed: bool

def fingerprint(path):
    digest=sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''): digest.update(chunk)
    return digest.hexdigest()

def json_bytes(value):
    return (json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode('utf-8')

def write(path,value):
    """Replace one JSON file atomically; a crash cannot truncate the old file."""
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.'+path.name+'.',suffix='.tmp',delete=False) as stream:
            temporary=Path(stream.name)
            stream.write(json_bytes(value)); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary,path)
    finally:
        if temporary is not None: temporary.unlink(missing_ok=True)

BUNDLE_NAMES = ('catalogue.json','sources.json','splits.json','collection-status.json')
JOURNAL_NAME = '.collection-transaction.json'

def retrieval_limits(protocol):
    """Legacy studies default to120; the approved amendment permits at most125.

    Protocol values may tighten, but never relax the12GiB/batch12 boundary.
    """
    caps=protocol.get('retrieval_caps',{})
    source_cap=caps.get('sources',120); byte_cap=caps.get('bytes',12*1024**3)
    if type(source_cap) is not int or not 1<=source_cap<=125:
        raise ValueError('Invalid source retrieval cap (maximum125)')
    if type(byte_cap) is not int or not 1<=byte_cap<=12*1024**3 or caps.get('batch',12)!=12:
        raise ValueError('Invalid byte/batch retrieval cap')
    return source_cap,byte_cap


def validate_retrieval(rows,protocol):
    source_cap,byte_cap=retrieval_limits(protocol)
    if not isinstance(rows,list): raise ValueError('Expected list of SourceRecord')
    for row in rows: validate_source(row)
    if len(rows)>source_cap or sum(r['bytes'] for r in rows)>byte_cap:
        raise ValueError('Retrieval cap exceeded')


def validate_collection_bundle(bundle,previous,protocol):
    """Fail closed before journal installation AND before recovery writes."""
    if set(bundle)!=set(BUNDLE_NAMES): raise ValueError('Invalid collection transaction bundle')
    rows=bundle['sources.json']; validate_retrieval(rows,protocol)
    if len({r['match_id'] for r in rows})!=len(rows) or bundle['splits.json']!=assign_splits(rows,protocol):
        raise ValueError('Invalid collection transaction sources/splits')
    if not isinstance(previous,list) or rows[:len(previous)]!=previous:
        raise ValueError('Collection transaction changes existing sources')


def recover_collection(output,protocol):
    """Roll forward only a hash-verified interrupted manifest bundle.

    Before touching any target, require every file to be an exact pre-transaction
    or intended post-transaction version. Unjournaled mismatches remain errors.
    """
    journal_path=output/JOURNAL_NAME
    if not journal_path.is_file(): return
    if protocol!=json.loads((output/'protocol.json').read_text(encoding='utf-8-sig')): raise ValueError('Collection protocol argument differs from disk')
    journal=json.loads(journal_path.read_text(encoding='utf-8'))
    payload=journal.get('payload')
    if not isinstance(payload,dict) or journal.get('sha256')!=sha256(json_bytes(payload)).hexdigest():
        raise ValueError('Corrupt collection transaction journal')
    if payload.get('protocol_sha256')!=fingerprint(output/'protocol.json'):
        raise ValueError('Collection transaction protocol changed')
    after=payload.get('after',{}); before=payload.get('before',{})
    if set(after)!=set(BUNDLE_NAMES) or set(before)!=set(BUNDLE_NAMES):
        raise ValueError('Invalid collection transaction bundle')
    validate_collection_bundle(after,payload.get('previous_sources'),protocol)
    target_hashes={name:sha256(json_bytes(after[name])).hexdigest() for name in BUNDLE_NAMES}
    current={name:fingerprint(output/name) if (output/name).is_file() else None for name in BUNDLE_NAMES}
    for name in BUNDLE_NAMES:
        if current[name] not in (before[name],target_hashes[name]):
            raise ValueError(f'Collection transaction target corrupted: {name}')
    for name in BUNDLE_NAMES:
        if current[name]!=target_hashes[name]: write(output/name,after[name])
    journal_path.unlink()

def commit_collection(output,protocol,bundle,previous_sources):
    if (output/JOURNAL_NAME).exists(): raise ValueError('Pending collection transaction requires recovery')
    if protocol!=json.loads((output/'protocol.json').read_text(encoding='utf-8-sig')): raise ValueError('Collection protocol argument differs from disk')
    validate_collection_bundle(bundle,previous_sources,protocol)
    payload=dict(protocol_sha256=fingerprint(output/'protocol.json'),
                 before={name:fingerprint(output/name) if (output/name).is_file() else None for name in BUNDLE_NAMES},
                 after=bundle,previous_sources=previous_sources)
    # The durable journal is installed before replacing any bundle member.
    write(output/JOURNAL_NAME,dict(payload=payload,sha256=sha256(json_bytes(payload)).hexdigest()))
    recover_collection(output,protocol)

def validate_source(row) -> SourceRecord:
    if type(row.get('match_id')) is not int or row['match_id'] <= 0: raise ValueError('Invalid match_id')
    if not isinstance(row.get('map'),str) or not row['map']: raise ValueError('Invalid map')
    if not isinstance(row.get('url'),str) or not row['url'].startswith(BASE): raise ValueError('Invalid URL')
    if not isinstance(row.get('file'),str) or Path(row['file']).name != row['file'] or '/' in row['file'] or '\\' in row['file']: raise ValueError('Unsafe filename')
    if type(row.get('bytes')) is not int or row['bytes'] <= 0: raise ValueError('Invalid byte length')
    if not isinstance(row.get('sha256'),str) or not re.fullmatch('[0-9a-f]{64}',row['sha256']): raise ValueError('Invalid SHA256')
    return row

def validate_exclusion(row) -> ExclusionRecord:
    if not isinstance(row.get('source_path'),str) or not re.fullmatch('[0-9a-f]{64}',row.get('source_sha256','')): raise ValueError('Invalid exclusion provenance')
    if not isinstance(row.get('extracted_ids'),list) or any(type(n) is not int or n<=0 for n in row['extracted_ids']): raise ValueError('Invalid excluded IDs')
    if not isinstance(row.get('limitations'),list) or any(not isinstance(s,str) for s in row['limitations']): raise ValueError('Invalid limitations')
    return row

def validate_splits(manifest) -> SplitManifest:
    if manifest.get('schema_version')!=1 or not isinstance(manifest.get('seed'),str) or set(manifest.get('groups',{}))!=set(SPLITS): raise ValueError('Invalid split schema')
    seen={}; pairs={}
    for split,rows in manifest['groups'].items():
        for row in rows:
            mid=row['match_id']
            if type(mid) is not int or mid<=0: raise ValueError('Invalid split match_id')
            if mid in seen and seen[mid]!=split: raise ValueError('Match crosses splits')
            seen[mid]=split
            pair=row.get('pair_id')
            if pair is not None:
                if pair in pairs and pairs[pair]!=(mid,split): raise ValueError('Pair crosses matches or splits')
                pairs[pair]=(mid,split)
    return manifest

def validate_seal(manifest) -> SealManifest:
    if manifest.get('schema_version')!=1 or type(manifest.get('sealed')) is not bool or type(manifest.get('full_window_coverage')) is not bool or not isinstance(manifest.get('files'),dict): raise ValueError('Invalid seal schema')
    if any(not isinstance(k,str) or not re.fullmatch('[0-9a-f]{64}',v) for k,v in manifest['files'].items()): raise ValueError('Invalid seal hashes')
    if manifest['sealed'] and (not manifest['full_window_coverage'] or not manifest['files']): raise ValueError('Cannot seal incomplete coverage')
    return manifest

def known_sources(public_manifests: list[Path], history_root: Path) -> dict:
    paths=set(Path(p).resolve() for p in public_manifests)
    paths.update(p.resolve() for p in (history_root/'data').rglob('manifest.json'))
    records=[]; excluded=set(); missing=[]
    for path in sorted(paths,key=str):
        if not path.is_file(): missing.append(str(path)); continue
        ids=set(); limitations=[]
        def walk(value):
            if isinstance(value,dict):
                for key,item in value.items():
                    if key=='match_id':
                        if type(item) is int and item>0: ids.add(item)
                        else: raise ValueError(f'Invalid structured match_id in {path}')
                    elif isinstance(item,str) and key in ('source','source_path','url','video','file'):
                        limitations.append(f'Unresolved source string (no inferred ID): {item}')
                    walk(item)
            elif isinstance(value,list):
                for item in value: walk(item)
        walk(json.loads(path.read_text(encoding='utf-8-sig')))
        unique=sorted(set(limitations))
        limited=unique[:20]
        if len(unique)>20: limited.append(f'{len(unique)-20} additional unresolved strings; full input is identified by source_sha256')
        row=validate_exclusion(dict(source_path=str(path),source_sha256=fingerprint(path),extracted_ids=sorted(ids),limitations=limited))
        records.append(row); excluded.update(ids)
    return dict(schema_version=1,excluded_ids=sorted(excluded),records=records,missing_public_manifests=missing,limitations=['Full V18 historical training provenance remains unverified; opaque strings are not guessed.'])

def select_sources(catalog: list[dict], excluded: set[int], seed: str) -> list[dict]:
    maps=defaultdict(list)
    for row in catalog:
        if row['match_id'] not in excluded: maps[row['map']].append(row)
    queues={m:deque(sorted(rows,key=lambda r:(sha256((seed+r['path']).encode()).hexdigest(),r['path']))) for m,rows in sorted(maps.items())}
    selected=[]; seen=set(excluded)
    while any(queues.values()):
        for queue in queues.values():
            while queue and queue[0]['match_id'] in seen: queue.popleft()
            if queue:
                row=queue.popleft(); selected.append(row); seen.add(row['match_id'])
    return selected

def assign_splits(rows: list[dict], protocol: dict) -> SplitManifest:
    groups={s:[] for s in SPLITS}; seed=protocol['seed']
    # Fixed 20/15/10/55 percent buckets are assigned before any pixel review.
    for row in rows:
        bucket=int(sha256((seed+str(row['match_id'])).encode()).hexdigest(),16)%100
        split='train' if bucket<20 else 'development' if bucket<35 else 'calibration' if bucket<45 else 'final'
        groups[split].append(row)
    return validate_splits(dict(schema_version=1,seed=seed,groups=groups))

def catalogue_listing(path, snapshot, page_cap):
    url=API+path+'?limit=1000'; rows=[]; pages=[]
    while url:
        if len(pages)>=page_cap:
            snapshot.append(dict(path=path,pages=pages,complete=False,reason='pagination cap')); return rows,False
        for attempt in range(3):
            try:
                with urlopen(url,timeout=60) as response:
                    body=response.read(); link=response.headers.get('Link','')
                break
            except OSError:
                if attempt==2: raise
                time.sleep(0.5*(attempt+1))
        page=json.loads(body)
        pages.append(dict(url=url,sha256=sha256(body).hexdigest(),rows=page)); rows.extend(page)
        next_links=re.findall(r'<([^>]+)>;\s*rel="?next"?',link)
        url=next_links[0] if next_links else None
    snapshot.append(dict(path=path,pages=pages,complete=True)); return rows,True

def collect(args):
    args.output.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((args.output/'protocol.json').read_text(encoding='utf-8-sig'))
    source_cap,byte_cap=retrieval_limits(protocol)
    if type(args.count) is not int or not 1<=args.count<=source_cap: raise ValueError('Requested count exceeds protocol retrieval cap')
    if protocol['seed']!=args.seed: raise ValueError('Seed differs from protocol')
    recover_collection(args.output,protocol)
    if not (args.history_root/'data').is_dir(): raise ValueError('Missing historical data root')
    exclusions=known_sources([ROOT/'data/sources.json',ROOT/'data/next/sources.json',ROOT/'data/calibration.json'],args.history_root)
    if exclusions['missing_public_manifests']: raise ValueError('Missing required public provenance manifests')
    existing_path=args.output/'sources.json'
    existing=json.loads(existing_path.read_text(encoding='utf-8-sig')) if existing_path.is_file() else []
    validate_retrieval(existing,protocol)
    existing_splits=args.output/'splits.json'
    if existing and (not existing_splits.is_file() or json.loads(existing_splits.read_text()) != assign_splits(existing,protocol)):
        raise ValueError('Existing immutable split does not match protocol; refusing collection')
    if any(r['match_id'] in exclusions['excluded_ids'] for r in existing): raise ValueError('Existing source now overlaps exclusions')
    write(args.output/'exclusions.json',exclusions)
    if len(existing)>=args.count:
        print('Existing immutable sources already satisfy requested count',len(existing)); return
    prior_path=args.output/'catalogue.json'
    prior=json.loads(prior_path.read_text()) if prior_path.is_file() else {}
    snapshot=prior.get('pages',[]); catalogue=[]; complete=True
    matches,ok=catalogue_listing('rounds',snapshot,args.page_cap); complete &= ok
    excluded=set(exclusions['excluded_ids']) | {r['match_id'] for r in existing}
    # Full top-level match pagination; bounded match-map discovery is explicit.
    candidates=sorted((r for r in matches if r['type']=='directory' and int(r['path'].split('=')[-1]) not in excluded),key=lambda r:sha256((args.seed+r['path']).encode()).hexdigest())
    discovery_hit=len(candidates)>args.catalogue_matches
    for match in candidates[:args.catalogue_matches]:
        maps,ok=catalogue_listing(match['path'],snapshot,args.page_cap); complete &= ok
        for m in maps:
            if m['type']=='directory': catalogue.append(dict(match_id=int(match['path'].split('=')[-1]),map=m['path'].split('=')[-1],path=m['path']))
    selected=select_sources(catalogue,excluded,args.seed)
    sources=list(existing); rejected=prior.get('rejected',[]); budget=sum(r['bytes'] for r in existing)
    for row in selected:
        if len(sources)>=args.count: break
        rounds,ok=catalogue_listing(row['path'],snapshot,args.page_cap); complete &= ok
        found=None
        for round_row in sorted((r for r in rounds if r['type']=='directory'),key=lambda r:r['path']):
            players,ok=catalogue_listing(round_row['path'],snapshot,args.page_cap); complete &= ok
            for player in sorted((r for r in players if r['type']=='directory'),key=lambda r:r['path']):
                files,ok=catalogue_listing(player['path'],snapshot,args.page_cap); complete &= ok
                found=next((f for f in files if f['path'].endswith('/video.mp4') and f.get('lfs',{}).get('oid')),None)
                if found: break
            if found: break
        if not found:
            rejected.append(dict(**row,reason='No deterministic round/player with SHA256 metadata')); continue
        size=found['size']; digest=found['lfs']['oid'].removeprefix('sha256:')
        if budget+size>byte_cap: rejected.append(dict(**row,reason='Protocol byte retrieval cap')); break
        sources.append(validate_source(dict(match_id=row['match_id'],map=row['map'],url=BASE+found['path'],file=f"p2-{row['match_id']}.mp4",bytes=size,sha256=digest)))
        budget+=size
        print('selected',row['match_id'],row['map'],size,flush=True)
    catalogue_manifest=dict(schema_version=1,pages=snapshot,catalogue=prior.get('catalogue',[])+catalogue,complete=complete and not discovery_hit,discovery_match_cap=args.catalogue_matches,discovery_cap_hit=discovery_hit,rejected=rejected)
    collection_status=dict(schema_version=1,status='incomplete',reason='Quotas and full-window annotation not yet verified',verification='expected LFS metadata; download required for local byte verification',sources=len(sources),bytes=budget,source_cap=source_cap,byte_cap=byte_cap,catalogue_complete=complete and not discovery_hit)
    commit_collection(args.output,protocol,{'catalogue.json':catalogue_manifest,'sources.json':sources,'splits.json':assign_splits(sources,protocol),'collection-status.json':collection_status},existing)

def download(args):
    rows=json.loads(args.manifest.read_text(encoding='utf-8-sig'))
    protocol_path=getattr(args,'protocol',None) or args.manifest.parent/'protocol.json'
    protocol=json.loads(protocol_path.read_text(encoding='utf-8-sig')) if protocol_path.is_file() else {}
    if getattr(args,'protocol',None) is not None and not protocol_path.is_file(): raise ValueError('Missing explicit protocol')
    validate_retrieval(rows,protocol)
    args.destination.mkdir(parents=True,exist_ok=True)
    fetch=runpy.run_path(str(ROOT/'src/collect-new-matches.py'))['fetch_row']
    verified=[]
    for start in range(0,len(rows),12):
        for row in rows[start:start+12]:
            for attempt in range(3):
                try:
                    fetch(row,args.destination); break
                except OSError:
                    if attempt==2: raise
                    print('retry transport',row['match_id'],attempt+1,flush=True)
            verified.append(dict(file=row['file'],match_id=row['match_id'],bytes=(args.destination/row['file']).stat().st_size,sha256=fingerprint(args.destination/row['file'])))
            write(args.destination/'verification.json',dict(schema_version=1,manifest_sha256=fingerprint(args.manifest),verified=verified))
            print('verified',row['match_id'],flush=True)
        print('batch complete',start//12+1,flush=True)

def crop_point(x, y):
    """Source pixel coordinates to the fixed 960x720 crop, including edges."""
    return ((x-160)/960, y/720)


def _identity(value):
    return isinstance(value,str) and bool(value.strip())


def _integer(value):
    return type(value) is int and value >= 0


def _box(box):
    if not isinstance(box,list) or len(box)!=4 or any(type(v) not in (int,float) or not math.isfinite(v) for v in box):
        raise ValueError('Invalid visible box')
    x1,y1,x2,y2=box
    if not (160<=x1<x2<=1120 and 0<=y1<y2<=720): raise ValueError('Box outside evaluated crop')


def validate_annotations(annotations:dict, splits:dict, sources:list[dict])->None:
    """Validate full, model-blind GT; quotas and independent review are seal gates.

    Every inclusive review window must have a reviewed frame record for every
    frame, including empty frames. Sparse candidate scans cannot pass this gate.
    """
    validate_splits(splits)
    if annotations.get('schema_version')!=1: raise ValueError('Invalid annotation schema')
    source_ids={r['match_id'] for r in sources}
    if len(source_ids)!=len(sources): raise ValueError('Duplicate source match')
    group_ids=[r['match_id'] for rows in splits['groups'].values() for r in rows]
    if len(group_ids)!=len(set(group_ids)) or set(group_ids)!=source_ids: raise ValueError('Sources/splits mismatch')
    frames={}
    for row in annotations.get('frames',[]):
        key=(row.get('match_id'),row.get('frame'))
        if type(key[0]) is not int or key[0] not in source_ids or not _integer(key[1]) or key in frames: raise ValueError('Unknown/duplicate frame')
        if row.get('coverage')!='full' or not _identity(row.get('reviewed_by')): raise ValueError('Unreviewed frame or incomplete coverage')
        if not isinstance(row.get('players'),list): raise ValueError('Missing all-player annotation')
        player_ids=set()
        for player in row['players']:
            if not _identity(player.get('id')) or player['id'] in player_ids: raise ValueError('Missing/duplicate stable player id')
            player_ids.add(player['id'])
            _box(player.get('box'))
            if player.get('team') is not None and (type(player['team']) is not int or player['team'] not in (0,1)): raise ValueError('Team mapping must be 0=T,1=CT or null')
            head=player.get('head')
            if head is not None:
                if not isinstance(head,list) or len(head)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in head): raise ValueError('Invalid head')
                x1,y1,x2,y2=player['box']
                if not (x1<=head[0]<=x2 and y1<=head[1]<=y2): raise ValueError('Head outside visible box')
        frames[key]=row
    covered=set()
    for window in annotations.get('review_windows',[]):
        mid,start,stop=window.get('match_id'),window.get('start'),window.get('stop')
        if type(mid) is not int or mid not in source_ids or not _integer(start) or not _integer(stop) or start>stop or not _identity(window.get('reviewed_by')): raise ValueError('Unreviewed/invalid window')
        for frame in range(start,stop+1):
            if (mid,frame) not in frames: raise ValueError('Missing full-window frame')
            covered.add((mid,frame))
    if set(frames)!=covered: raise ValueError('Frame outside reviewed window')
    for window in annotations.get('empty_windows',[]):
        mid,start,stop=window.get('match_id'),window.get('start'),window.get('stop')
        if not _integer(start) or not _integer(stop) or start>stop: raise ValueError('Invalid empty window')
        for frame in range(start,stop+1):
            row=frames.get((mid,frame))
            if row is None or row['players']: raise ValueError('Empty-positive overlap or missing empty coverage')
    episode_ids=set()
    for episode in annotations.get('episodes',[]):
        eid=episode.get('id'); mid=episode.get('match_id'); first=episode.get('first'); last=episode.get('last_partial'); full=episode.get('full_frame')
        if not _identity(eid) or eid in episode_ids or mid not in source_ids or not _integer(first) or not _integer(last) or last<first: raise ValueError('Invalid episode')
        episode_ids.add(eid)
        if type(episode.get('censored')) is not bool or episode['censored']!=(full is None): raise ValueError('Explicit full/censoring required')
        if full is not None and (not _integer(full) or full!=last+1): raise ValueError('Full frame must follow partial interval')
        stop=last if full is None else full
        target=episode.get('target_player_id')
        previous=frames.get((mid,first-1))
        if not _identity(target) or previous is None or any(p['id']==target for p in previous['players']): raise ValueError('First requires reviewed first-1 with target absent')
        boxes=episode.get('boxes_by_frame',{})
        for index in range(first,stop+1):
            row=frames.get((mid,index))
            if row is None or not row['players'] or str(index) not in boxes: raise ValueError('Missing partial/full frame')
            _box(boxes[str(index)])
            if not any(p['id']==target and p['box']==boxes[str(index)] for p in row['players']): raise ValueError('Episode target missing from all-player GT')
        if not isinstance(episode.get('boundary_review'),dict): raise ValueError('Missing boundary review')
    seen=set(); pairs=defaultdict(list)
    train_ids={r['match_id'] for r in splits['groups']['train']}
    for sample in annotations.get('train_samples',[]):
        key=(sample.get('match_id'),sample.get('frame')); kind=sample.get('kind'); row=frames.get(key)
        if key in seen or key[0] not in train_ids or row is None or kind not in ('first_fragment','paired_empty','similar_empty'): raise ValueError('Invalid train sample')
        seen.add(key)
        if pose_lines(row) is None: raise ValueError('Unknown-positive train sample must be excluded whole')
        if kind=='first_fragment':
            if not any(e['match_id']==key[0] and e['first']==key[1] for e in annotations.get('episodes',[])): raise ValueError('First sample is not episode first')
        elif row['players']: raise ValueError('Positive frame cannot be empty sample')
        if kind in ('first_fragment','paired_empty'):
            if not _identity(sample.get('pair_id')): raise ValueError('Missing train pair_id')
            pairs[sample['pair_id']].append((key[0],kind))
    for pair in pairs.values():
        if len(pair)!=2 or pair[0][0]!=pair[1][0] or {p[1] for p in pair}!={'first_fragment','paired_empty'}: raise ValueError('Incomplete/cross-match train pair')


def pose_lines(frame):
    """None means exclude the entire unknown-positive frame, never background."""
    if any(p.get('team') is None for p in frame['players']): return None
    lines=[]
    for player in frame['players']:
        _box(player['box']); x1,y1,x2,y2=player['box']
        cx,cy=crop_point((x1+x2)/2,(y1+y2)/2)
        values=[player['team'],cx,cy,(x2-x1)/960,(y2-y1)/720]
        values.extend([0,0,0] if player.get('head') is None else [*crop_point(*player['head']),2])
        lines.append(' '.join(format(v,'.10g') for v in values))
    return lines


def load_inputs(directory):
    return {name:json.loads((directory/(name+'.json')).read_text(encoding='utf-8-sig')) for name in ('protocol','sources','splits','annotations','reviews')}


def review_target_digest(annotations,kind,item):
    """Bind critic approval to both the interval and the actual all-player GT."""
    start=item['start'] if kind=='window' else item['first']-1
    stop=item['stop'] if kind=='window' else item['full_frame'] if item['full_frame'] is not None else item['last_partial']
    frames=sorted((r for r in annotations['frames'] if r['match_id']==item['match_id'] and start<=r['frame']<=stop),key=lambda r:r['frame'])
    return sha256(json_bytes(dict(kind=kind,item=item,frames=frames))).hexdigest()


def export_pose_dataset(annotations:dict,splits:dict,media:Path,output:Path)->dict:
    """Export only selected training frames and development val, JPEG quality98."""
    import cv2
    sources=[r for rows in splits['groups'].values() for r in rows]
    for source in sources: validate_source(source)
    validate_annotations(annotations,splits,sources)
    lookup={r['match_id']:r for r in sources}; frame_lookup={(r['match_id'],r['frame']):r for r in annotations['frames']}
    train={(r['match_id'],r['frame']):r for r in annotations.get('train_samples',[])}
    dev={r['match_id'] for r in splits['groups']['development']}
    report=dict(schema_version=1,exported={'train':0,'val':0},excluded=[],samples=[],pair_metadata=annotations.get('train_samples',[]))
    # A fresh directory prevents stale labels silently surviving re-export.
    if output.exists() and any(output.iterdir()): raise ValueError('Export output must be empty to prevent stale cache')
    for split in ('train','val'):
        (output/'images'/split).mkdir(parents=True,exist_ok=True); (output/'labels'/split).mkdir(parents=True,exist_ok=True)
    for key,row in sorted(frame_lookup.items()):
        split='train' if key in train else 'val' if key[0] in dev else None
        if split is None: continue
        lines=pose_lines(row)
        if lines is None:
            report['excluded'].append(dict(match_id=key[0],frame=key[1],reason='unknown-positive: entire pose frame excluded')); continue
        source=lookup[key[0]]
        if key[0] not in report.setdefault('verified_matches',[]):
            path=media/source['file']
            if not path.is_file() or path.stat().st_size!=source['bytes'] or fingerprint(path)!=source['sha256']: raise ValueError('Export media hash mismatch')
            report['verified_matches'].append(key[0])
        cap=cv2.VideoCapture(str(media/lookup[key[0]]['file']))
        try:
            if int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))!=1280 or int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))!=720 or abs(cap.get(cv2.CAP_PROP_FPS)-32)>0.01: raise ValueError('Media geometry/fps mismatch')
            cap.set(cv2.CAP_PROP_POS_FRAMES,key[1]); ok,image=cap.read()
            if not ok: raise ValueError('Missing media frame')
        finally: cap.release()
        stem=f'{key[0]}-{key[1]:06d}'; image_path=output/'images'/split/(stem+'.jpg'); label_path=output/'labels'/split/(stem+'.txt')
        if not cv2.imwrite(str(image_path),image[:,160:1120], [cv2.IMWRITE_JPEG_QUALITY,98]): raise OSError('JPEG export failed')
        label_path.write_text('\n'.join(lines)+ ('\n' if lines else ''),encoding='utf-8')
        report['exported'][split]+=1
        report['samples'].append(dict(match_id=key[0],frame=key[1],split=split,image_sha256=fingerprint(image_path),label_sha256=fingerprint(label_path)))
    (output/'dataset.yaml').write_text(f'path: {output.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: T\n  1: CT\nkpt_shape: [1, 3]\nflip_idx: [0]\n',encoding='utf-8')
    report['input_digest']=sha256(json_bytes(dict(annotations=annotations,splits=splits))).hexdigest()
    write(output/'export.json',report)
    return report


def seal_dataset(paths:dict[str,Path])->dict:
    required={'protocol','sources','splits','annotations','reviews'}
    if not required<=paths.keys(): raise ValueError('Seal requires protocol/sources/splits/GT/reviews')
    values={name:json.loads(paths[name].read_text(encoding='utf-8-sig')) for name in required}
    a,s,p=values['annotations'],values['splits'],values['protocol']
    validate_retrieval(values['sources'],p)
    validate_annotations(a,s,values['sources'])
    if p.get('class_names')!={'0':'T','1':'CT'}: raise ValueError('Team mapping mismatch')
    if s!=assign_splits(values['sources'],p): raise ValueError('Immutable protocol split changed')
    reviews=values['reviews'].get('records',[])
    for kind,items in [('window',a.get('review_windows',[])),('episode',a.get('episodes',[]))]:
        for item in items:
            identity=item.get('id') if kind=='episode' else f"{item['match_id']}:{item['start']}:{item['stop']}"
            digest=review_target_digest(a,kind,item)
            owner=item.get('reviewed_by') if kind=='window' else item['boundary_review'].get('reviewed_by')
            valid=[r for r in reviews if r.get('kind')==kind and r.get('target')==identity and r.get('target_sha256')==digest and r.get('resolution')=='approved' and _identity(r.get('reviewed_by')) and r['reviewed_by']!=owner]
            if not _identity(owner) or not valid: raise ValueError('Missing independent critic review for '+str(identity))
    frames={(r['match_id'],r['frame']):r for r in a['frames']}
    stats={}
    for split,rows in s['groups'].items():
        ids={r['match_id'] for r in rows}; selected=[r for r in a['frames'] if r['match_id'] in ids]
        episodes=[e for e in a['episodes'] if e['match_id'] in ids]
        samples=[r for r in a.get('train_samples',[]) if r['match_id'] in ids] if split=='train' else selected
        used={r['match_id'] for r in samples}; maps=[r['map'] for r in rows if r['match_id'] in used]
        q=p['quotas'][split]
        empty={(w['match_id'],f) for w in a['empty_windows'] if w['match_id'] in ids for f in range(w['start'],w['stop']+1)}
        stats[split]=dict(frames=len(samples),matches=len(used),maps=len(set(maps)),episodes=len(episodes),empty_frames=len(empty))
        if len(used)<q['min_matches'] or len(set(maps))<q.get('min_maps',0) or len(episodes)<q.get('min_episodes',0) or len(empty)<q.get('empty_frames',0): raise ValueError('Quota incomplete: '+split)
        if split=='development' and len({e['match_id'] for e in episodes})<q['min_matches']: raise ValueError('Development episode match quota incomplete')
        # DEV/FINAL match minima apply to episodes; only CAL requires empty-match diversity.
        if split=='calibration' and len({mid for mid,_ in empty})<q['min_matches']: raise ValueError('Empty match quota incomplete: '+split)
        if split=='train':
            if len(samples)!=q['frames']: raise ValueError('Train must contain exactly 80 frames')
            for key,kind in [('first_fragments','first_fragment'),('paired_empty','paired_empty'),('similar_empty','similar_empty')]:
                if sum(r['kind']==kind for r in samples)!=q[key]: raise ValueError('Train category quota incomplete')
        if split=='final':
            episode_maps=[next(r['map'] for r in rows if r['match_id']==e['match_id']) for e in episodes]
            if len(set(episode_maps))<q['min_maps']: raise ValueError('Final episode map quota incomplete')
            if any(episode_maps.count(m)/len(episode_maps)>q['max_map_fraction'] for m in set(episode_maps)): raise ValueError('Final map concentration exceeded')
            if len({e['match_id'] for e in episodes})<q['min_matches']: raise ValueError('Final episode match quota incomplete')
    result=dict(schema_version=1,files={name:fingerprint(paths[name]) for name in sorted(required)},full_window_coverage=True,sealed=True,statistics=stats)
    result['dataset_digest']=sha256(json_bytes(result['files'])).hexdigest()
    return validate_seal(result)


def verify_seal(directory):
    manifest=validate_seal(json.loads((directory/'seal.json').read_text(encoding='utf-8-sig')))
    if not manifest['sealed']: raise ValueError('Dataset not sealed')
    current=seal_dataset({name:directory/(name+'.json') for name in ('protocol','sources','splits','annotations','reviews')})
    if current!=manifest: raise ValueError('Dataset inputs changed after seal; downstream cache invalid')
    return manifest


def annotation_command(args):
    values=load_inputs(args.inputs)
    validate_annotations(values['annotations'],values['splits'],values['sources'])
    if args.command=='export':
        print(json.dumps(export_pose_dataset(values['annotations'],values['splits'],args.media,args.output)['exported']))
    elif args.command=='seal':
        result=seal_dataset({name:args.inputs/(name+'.json') for name in values}); write(args.output,result); print('SEALED',result['dataset_digest'])
    else: print('PASS: full frame/window annotation structure (seal quotas/reviews not asserted)')


def main():
    parser=argparse.ArgumentParser(description=__doc__); commands=parser.add_subparsers(dest='command',required=True)
    c=commands.add_parser('collect'); c.add_argument('--history-root',type=Path,required=True); c.add_argument('--output',type=Path,required=True); c.add_argument('--seed',required=True); c.add_argument('--count',type=int,default=12); c.add_argument('--catalogue-matches',type=int,default=48,help='Discovery cap per invocation; raise/continue to append immutable sources up to protocol retrieval cap (legacy120; approved maximum125)'); c.add_argument('--page-cap',type=int,default=20)
    d=commands.add_parser('download'); d.add_argument('--manifest',type=Path,required=True); d.add_argument('--destination',type=Path,required=True); d.add_argument('--protocol',type=Path,help='Defaults to protocol.json beside manifest; absent legacy protocol uses120')
    for name in ('validate','export','seal'):
        command=commands.add_parser(name); command.add_argument('--inputs',type=Path,required=True)
        if name in ('export','seal'): command.add_argument('--output',type=Path,required=True)
        if name=='export': command.add_argument('--media',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='collect' and (args.count<1 or args.count>125 or args.catalogue_matches<1 or args.page_cap<1): parser.error('Positive bounded collection counts required (count <=125; protocol may be stricter)')
    {'collect':collect,'download':download,'validate':annotation_command,'export':annotation_command,'seal':annotation_command}[args.command](args)

if __name__=='__main__': main()
