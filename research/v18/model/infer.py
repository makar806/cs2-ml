"""Offline manifest inference.Reads no target polygons/masks."""
import argparse,json
from pathlib import Path
from point_data import FrozenSamples,sha
from point_runtime import PointLocalizer

def main(args):
    if args.output.exists():raise FileExistsError(args.output)
    source=FrozenSamples(args.manifest,False);model=PointLocalizer(args.checkpoint,args.device)
    groups={}
    for i in range(len(source.samples)):
        r,im,d,_=source.item(i)
        key=(r['match_id'],r['frame'],r['image_path'])
        groups.setdefault(key,[]).append((r,im,d))
    rows=[]
    for group in groups.values():
        detections=[g[2] for g in group]
        predictions=model(group[0][1],detections)
        for (r,_,original),d in zip(group,predictions):
            assert all(d[k]==v for k,v in original.items())
            rows.append(dict(id=r['id'],match_id=r['match_id'],frame=r['frame'],detection_index=r['detection_index'],detection=d))
    report=dict(schema_version=1,checkpoint_sha256=sha(args.checkpoint),manifest_sha256=sha(args.manifest),
        contract='same detections/boxes/scores;point_xy added;no detector/NMS/threshold change',samples=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('SAVED',args.output,'samples',len(rows))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu');main(p.parse_args())
