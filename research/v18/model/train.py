"""Fixed-last-state point pilot;no TEST/FINAL reads or model selection."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,json,random,time
from dataclasses import replace
from pathlib import Path
import cv2,numpy as np,torch
from torch.utils.data import DataLoader
from point_model import Config,HeatmapPointNet,heatmap_loss
from point_data import FrozenSamples,PointDataset,sha,WEIGHT_SHA,THRESHOLD
from point_runtime import PointLocalizer

def point_inside(pt,mask):
    x,y=map(lambda z:int(np.floor(z+.5)),pt)
    return bool(0<=y<mask.shape[0] and 0<=x<mask.shape[1] and mask[y,x]>0)

def evaluate(localizer,source,train_matches):
    if source.split!='dev':raise ValueError('Evaluation requires split dev')
    if source.match_ids & set(train_matches):raise ValueError('TRAIN/DEV match leakage')
    rows=[]
    for i in range(len(source.samples)):
        r,im,d,mask=source.item(i);p=localizer(im,[d])[0]
        rows.append(dict(id=r['id'],match_id=r['match_id'],frame=r['frame'],detection_index=r['detection_index'],
            baseline_inside=point_inside(d['center_xy'],mask),learned_inside=point_inside(p['point_xy'],mask),
            baseline_xy=d['center_xy'],point_xy=p['point_xy'],point_method=p['point_method']))
    return dict(scope='matched-crop diagnostic only;not all-ID end-to-end recall',samples=len(rows),assigned_matches=len(source.match_ids),represented_matches=len({r['match_id'] for r in rows}),baseline_inside=sum(r['baseline_inside'] for r in rows),learned_inside=sum(r['learned_inside'] for r in rows),rows=rows)

def train(args):
    out=args.output.resolve()
    if out.exists():raise FileExistsError('Use a new empty run directory: '+str(out))
    cfg=replace(Config(),epochs=args.epochs,batch_size=args.batch_size,seed=args.seed)
    random.seed(cfg.seed);np.random.seed(cfg.seed);torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    source=FrozenSamples(args.train,True)
    if source.split not in ('train','smoke') or not source.samples:raise ValueError('Nonempty TRAIN required')
    dev=FrozenSamples(args.dev,True) if args.dev else None
    if dev and source.match_ids & dev.match_ids:raise ValueError('TRAIN/DEV match leakage')
    # Validate all original immutable records and deterministic unaugmented masks
    # before the first optimizer update. Never silently drop invalid targets.
    preflight=PointDataset(source,cfg,False)
    for i in range(len(preflight)):preflight[i]
    if dev:
        for i in range(len(dev.samples)):dev.item(i)
    model=HeatmapPointNet(cfg.width).to(args.device).float();initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
    loader=DataLoader(PointDataset(source,cfg,True),batch_size=cfg.batch_size,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(cfg.seed))
    out.mkdir(parents=True);logs=[];steps=0;started=time.perf_counter()
    for epoch in range(cfg.epochs):
        model.train();losses=[]
        for x,target,eligible in loader:
            optimizer.zero_grad(set_to_none=True);logits=model(x.to(args.device));loss,terms=heatmap_loss(logits,target.to(args.device),eligible.to(args.device))
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();steps+=1;losses.append(float(loss.detach()))
        row=dict(epoch=epoch+1,steps=steps,mean_loss=float(np.mean(losses)),last_terms=terms);logs.append(row)
        print(json.dumps(row),flush=True)
    model.eval();state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    changed=sum(not torch.equal(initial[k],v) for k,v in state.items())
    if not changed:raise AssertionError('No parameters trained')
    metadata=dict(train_manifest=str(source.path),train_manifest_sha256=sha(source.path),train_match_ids=sorted(source.match_ids),
        represented_train_match_ids=sorted({r['match_id'] for r in source.samples}),train_samples=len(source.samples),
        prediction_files_sha256=source.verified_predictions,steps=steps,epochs=cfg.epochs,changed_state_tensors=changed,
        selection='fixed last state;no DEV selection/early stopping',augmentation='TRAIN-only mirror/window-jitter/RGB-color-jitter;spatial masks follow exact transform',
        elapsed_seconds=time.perf_counter()-started,torch=str(torch.__version__),numpy=np.__version__,opencv=cv2.__version__,
        code_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')})
    checkpoint=dict(format='v18-visible-point-v1',config=cfg.dict(),detector_weights_sha256=WEIGHT_SHA,detector_threshold=THRESHOLD,state_dict=state,metadata=metadata)
    cp=out/'last.pt';torch.save(checkpoint,cp)
    reloaded=PointLocalizer(cp,args.device)
    if any(not torch.equal(v,reloaded.model.state_dict()[k].cpu()) for k,v in state.items()):raise AssertionError('Checkpoint reload mismatch')
    # Actual real-image forward/reload equality on the first TRAIN crop.
    _,im,d,_=source.item(0);direct=PointLocalizer(model=model,config=cfg,device=args.device)
    assert direct(im,[d])==reloaded(im,[d])
    report=dict(config=cfg.dict(),metadata=metadata,checkpoint_sha256=sha(cp),checkpoint_reload_exact=True,training_log=logs)
    if dev:report['dev_matched_crop']=evaluate(reloaded,dev,source.match_ids)
    (out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('SAVED',cp,'changed_tensors',changed,flush=True)
    if dev:print('DEV',json.dumps({k:v for k,v in report['dev_matched_crop'].items() if k!='rows'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train',type=Path,required=True);p.add_argument('--dev',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--batch-size',type=int,default=16);p.add_argument('--seed',type=int,default=42);train(p.parse_args())
