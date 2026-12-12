"""V18 structural audit and strictly bounded P2-only training helpers."""
import argparse
import hashlib
import json
import runpy
from pathlib import Path


def allowed_parameter(name: str) -> bool:
    return name.startswith('model.25.')


def apply_mask(model) -> list[str]:
    """Apply the exact audited parameter mask, including trainable BN affine."""
    selected={n:list(p.shape) for n,p in model.named_parameters() if allowed_parameter(n)}
    expected={'model.25.'+n:s for n,s in EXPECTED_SHAPES.items()}
    if selected != expected:
        raise ValueError('P2 whitelist tensor names/shapes differ from audited V18')
    for name,parameter in model.named_parameters():
        parameter.requires_grad_(allowed_parameter(name))
    return list(selected)


def assert_frozen_state(before: dict, after: dict, allowed: list[str]) -> None:
    """Only named parameters may change; no buffer is implicitly whitelisted."""
    import torch
    if before.keys()!=after.keys(): raise AssertionError('State keys changed')
    if not set(allowed)<=set('model.25.'+n for n in EXPECTED_SHAPES):
        raise AssertionError('Invalid frozen-state whitelist')
    for name,old in before.items():
        new=after[name]
        if old.shape!=new.shape or old.dtype!=new.dtype:
            raise AssertionError('State type/shape changed: '+name)
        if name not in allowed and not torch.equal(old.cpu(),new.cpu()):
            raise AssertionError('Frozen state changed: '+name)
        if not torch.isfinite(new).all(): raise AssertionError('Nonfinite state: '+name)


def export_canonical(model, source: Path, output: Path, metadata: dict) -> dict:
    """Save raw FP32 state, stripping only snapshot training runtime objects."""
    from copy import deepcopy
    import torch
    import ultralytics
    from p2_data import fingerprint
    snapshot=deepcopy(model).cpu().float().eval()
    if hasattr(snapshot,'criterion'): snapshot.criterion=None
    names=[n for n,p in model.named_parameters() if p.requires_grad]
    report={**metadata,'source_sha256':fingerprint(source),'trainable_names':names,
            'torch_version':str(torch.__version__),'ultralytics_version':ultralytics.__version__,
            'format':'raw-fp32-no-ema','selection':'fixed last state; no validation selection'}
    state=snapshot.state_dict()
    if not all(torch.isfinite(t).all() for t in state.values()): raise AssertionError('Nonfinite canonical state')
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix(output.suffix+'.tmp')
    try:
        torch.save({'model':snapshot,'ema':None,'optimizer':None,'p2_metadata':report,
                    'train_args':dict(getattr(model,'args',{}))},temporary)
        loaded=torch.load(temporary,map_location='cpu',weights_only=False)['model']
        if state.keys()!=loaded.state_dict().keys(): raise AssertionError('Canonical state keys changed')
        for name,value in loaded.state_dict().items():
            if not torch.equal(state[name],value): raise AssertionError('Canonical roundtrip mismatch: '+name)
            if value.is_floating_point() and value.dtype!=torch.float32: raise AssertionError('Canonical is not FP32')
        temporary.replace(output)
    finally: temporary.unlink(missing_ok=True)
    return report


# runpy does not execute train-candidate.main(): criterion must be patched explicitly
# by the caller for the whole setup/train/smoke lifetime.
_presence=runpy.run_path(str(Path(__file__).with_name('train-candidate.py')))
PresenceTrainer=_presence['PresenceTrainer']
presence_init_criterion=_presence['init_criterion']


class P2Trainer(PresenceTrainer):
    """Fixed two-epoch trainer; raw model is the only scientific checkpoint."""
    def build_optimizer(self,model,name='AdamW',lr=.00004,momentum=.9,decay=.01,iterations=160):
        self.p2_allowed=apply_mask(model)  # after BaseTrainer's freeze/re-enable loop
        optimizer=super().build_optimizer(model,name,lr,momentum,decay,iterations)
        for group in optimizer.param_groups:
            group['params']=[p for p in group['params'] if p.requires_grad]
        actual=[p for g in optimizer.param_groups for p in g['params']]
        expected=[p for n,p in model.named_parameters() if n in self.p2_allowed]
        if len(actual)!=12 or sum(p.numel() for p in actual)!=23904 or {id(p) for p in actual}!={id(p) for p in expected}:
            raise AssertionError('Optimizer expanded P2 whitelist')
        self.p2_before={n:t.detach().cpu().clone() for n,t in model.state_dict().items()}
        self.p2_actual_steps=0
        return optimizer

    def _model_train(self):
        import torch
        super()._model_train()
        for module in self.model.modules():
            if isinstance(module,torch.nn.BatchNorm2d): module.eval()
        if any(m.training for m in self.model.modules() if isinstance(m,torch.nn.BatchNorm2d)):
            raise AssertionError('BatchNorm training mode escaped')

    def get_dataloader(self,dataset_path,batch_size=1,rank=0,mode='train'):
        # Base setup still constructs a validator/test_loader. It must never read
        # development pixels; evaluation belongs to the separate full evaluator.
        if mode=='val': dataset_path=self.data['train']
        return super().get_dataloader(dataset_path,batch_size=1,rank=rank,mode=mode)

    def _setup_train(self):
        super()._setup_train()
        if len(self.train_loader.dataset)!=80 or len(self.train_loader)!=80 or self.accumulate!=1:
            raise AssertionError('Expected exactly 80 train batches and accumulation=1')
        self.metrics={}  # no inherited zero mAP presented as measured validation
        self._model_train()

    def optimizer_step(self):
        import torch
        if self.p2_actual_steps>=160: raise AssertionError('More than 160 updates forbidden')
        if self.amp: raise AssertionError('P2 requires FP32 without AMP')
        gradients=[p.grad for p in self.model.parameters() if p.requires_grad and p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all() for g in gradients):
            raise AssertionError('Missing or nonfinite gradients')
        # Framework optimizer_step also updates every floating EMA tensor. Disable
        # that branch; the dormant EMA exists solely for base-loop compatibility.
        ema=self.ema; self.ema=None
        try: super().optimizer_step()
        finally: self.ema=ema
        self.p2_actual_steps+=1
        assert_frozen_state(self.p2_before,self.model.state_dict(),self.p2_allowed)

    def validate(self):
        return {},None

    def _handle_nan_recovery(self,epoch):
        if self.loss is not None and not self.loss.isfinite():
            raise AssertionError('Nonfinite loss; recovery/extra updates forbidden')
        return False

    def save_model(self):
        # Never write framework EMA/half/best checkpoints or invoke its stripping.
        if self.epoch==1:
            if self.p2_actual_steps!=160: raise AssertionError('Canonical requires exactly 160 updates')
            assert_frozen_state(self.p2_before,self.model.state_dict(),self.p2_allowed)
            self.p2_export=export_canonical(self.model,self.p2_source,self.p2_output/'canonical.pt',
                                          {**self.p2_metadata,'actual_steps':self.p2_actual_steps})
        return False

    def final_eval(self):
        if self.epoch!=1 or self.p2_actual_steps!=160:
            raise AssertionError('P2 run did not complete exactly 2 x 80 updates')
        assert_frozen_state(self.p2_before,self.model.state_dict(),self.p2_allowed)

EXPECTED_FROM = [-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,[-1,6],-1,-1,[-1,4],-1,-1,[-1,13],-1,-1,[-1,10],-1,16,[-1,2],-1,[16,19,22,25]]
EXPECTED_TYPES = ['Conv','Conv','C3k2','Conv','C3k2','Conv','C3k2','Conv','C3k2','SPPF','C2PSA','Upsample','Concat','C3k2','Upsample','Concat','C3k2','Conv','Concat','C3k2','Conv','Concat','C3k2','Upsample','Concat','C3k2','Pose']
EXPECTED_SHAPES = {'cv1.conv.weight':[64,128,1,1], 'cv1.bn.weight':[64], 'cv1.bn.bias':[64], 'cv2.conv.weight':[64,96,1,1], 'cv2.bn.weight':[64], 'cv2.bn.bias':[64], 'm.0.cv1.conv.weight':[16,32,3,3], 'm.0.cv1.bn.weight':[16], 'm.0.cv1.bn.bias':[16], 'm.0.cv2.conv.weight':[32,16,3,3], 'm.0.cv2.bn.weight':[32], 'm.0.cv2.bn.bias':[32]}

def validate_architecture(report):
    expected = {'head_from':[16,19,22,25], 'strides':[8,16,32,4], 'names':{'0':'T','1':'CT'}, 'whitelist_parameters':23904, 'graph_from':EXPECTED_FROM, 'graph_types':EXPECTED_TYPES, 'whitelist_tensors':{'model.25.'+k:v for k,v in EXPECTED_SHAPES.items()}}
    for key, value in expected.items():
        if report.get(key) != value: raise ValueError(f'V18 architecture mismatch: {key}')
    for prefix, size in [('cv1',64),('cv2',64),('m.0.cv1',16),('m.0.cv2',32)]:
        for suffix, shape in [('running_mean',[size]),('running_var',[size]),('num_batches_tracked',[])]:
            if report['bn_buffers'].get(f'model.25.{prefix}.bn.{suffix}') != shape:
                raise ValueError('V18 architecture mismatch: BN buffers')
    return report

def inspect_v18(weights: Path) -> dict:
    import torch
    from ultralytics import YOLO
    model = YOLO(str(weights),task='pose').model.cpu().float().eval()
    buffers = dict(model.named_buffers())
    if not all(torch.isfinite(b).all() for b in buffers.values()): raise ValueError('Nonfinite buffer')
    tensors = {n:list(p.shape) for n,p in model.named_parameters() if n.startswith('model.25.')}
    report = dict(schema_version=1, mode='weights-only', weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(), head_from=model.model[26].f, strides=model.model[26].stride.tolist(), names={str(k):v for k,v in model.names.items()}, graph_from=[m.f for m in model.model], graph_types=[type(m).__name__ for m in model.model], whitelist_parameters=sum(p.numel() for n,p in model.named_parameters() if n.startswith('model.25.')), whitelist_tensors=tensors, bn_buffers={n:list(b.shape) for n,b in buffers.items() if '.bn.' in n}, dependency_path=[2,24,25,26], p2_head_index=3, limitation='Structural compatibility only; level-wise assignment awaits sealed annotations; no causal benefit established.')
    return validate_architecture(report)

def canonical_nms(boxes,scores,threshold=0.0):
    """Presence-only NMS at canonical floor0; no weak-score fallback."""
    import cv2
    import numpy as np
    boxes=np.asarray(boxes,dtype=np.float32).reshape(-1,4); scores=np.asarray(scores,dtype=np.float32)
    if scores.ndim!=1 or boxes.shape!=(len(scores),4) or not np.isfinite(boxes).all() or not np.isfinite(scores).all() or ((scores<0)|(scores>1)).any(): raise ValueError('Invalid finite float32 observations')
    if not np.isfinite(threshold) or threshold<0: raise ValueError('Invalid threshold')
    xywh=boxes.copy(); xywh[:,2:]-=xywh[:,:2]
    # OpenCV greedily processes a stable descending score order. Later entries
    # cannot change earlier survivors: once a prefix has 300 survivors, these
    # are exactly full NMS[:300]. Expand until that proof holds or all positive
    # candidates were processed; a fixed pre-NMS top-k would change results.
    positive=int((scores>0).sum())
    if not positive: return np.empty(0,dtype=int)
    box_list,score_list=xywh.tolist(),scores.tolist()
    prefix=min(1024,positive)
    while True:
        keep=np.asarray(cv2.dnn.NMSBoxes(box_list,score_list,0.0,0.7,eta=1.0,top_k=prefix),dtype=int).reshape(-1)
        if len(keep)>=300 or prefix==positive:
            keep=keep[:300]
            break
        prefix=min(prefix*2,positive)
    return keep[scores[keep]>=threshold]


def threshold_at_empty_budget(observations,budget=0.05):
    """Minimum threshold within FP-box/frame budget, excluding complete ties."""
    import numpy as np
    if budget<0 or not np.isfinite(budget): raise ValueError('Invalid FP budget')
    scores=sorted((float(np.float32(score)) for boxes,values in observations for score in np.asarray(values)[canonical_nms(boxes,values)]),reverse=True)
    allowed=int(len(observations)*budget)
    return float(np.nextafter(np.float32(scores[allowed]),np.float32(np.inf))) if allowed<len(scores) else 0.0


def annotated_audit(weights,annotations_path,splits_path,media):
    """Readonly assignment audit; only sealed development pixels enter forward."""
    from p2_data import verify_seal,load_inputs,fingerprint
    directory=annotations_path.parent
    seal=verify_seal(directory)  # Must precede model loading and all media reads.
    if annotations_path.resolve()!=(directory/'annotations.json').resolve() or splits_path.resolve()!=(directory/'splits.json').resolve(): raise ValueError('Annotated audit requires sealed sibling inputs')
    values=load_inputs(directory); annotations=values['annotations']; splits=values['splits']
    import cv2
    import numpy as np
    import torch
    from ultralytics.utils.tal import make_anchors
    from protocol import ROOT,network,raw_prediction
    Assigner=runpy.run_path(str(ROOT/'src/train-candidate.py'))['PresenceAssigner']
    ious=runpy.run_path(str(ROOT/'src/audit-fragments.py'))['ious']
    sources={r['match_id']:r for r in splits['groups']['development']}
    frames=[r for r in annotations['frames'] if r['match_id'] in sources]
    episodes={(e['match_id'],e['first'],e['target_player_id']):e['id'] for e in annotations['episodes'] if e['match_id'] in sources}
    empty_keys={(w['match_id'],f) for w in annotations['empty_windows'] if w['match_id'] in sources for f in range(w['start'],w['stop']+1)}
    empty=[]; rows=[]; first_observations=[]; saved={}; features={}
    torch.set_num_threads(2); cv2.setNumThreads(1)
    with network(weights,torch.device('cpu')) as model:
        head=model.model[-1]; assigner=Assigner(topk=10,num_classes=3,alpha=.5,beta=6.,stride=head.stride.tolist())
        hooks=[head.register_forward_hook(lambda module,inputs,output:saved.update(pred=output[1]))]
        for level,branch in enumerate(head.cv3):
            hooks.append(branch[-1].register_forward_pre_hook(lambda module,inputs,level=level:features.update({level:inputs[0].detach()})))
        try:
            for mid,source in sources.items():
                path=media/source['file']
                if not path.is_file() or path.stat().st_size!=source['bytes'] or fingerprint(path)!=source['sha256']: raise ValueError('Development media hash mismatch')
                capture=cv2.VideoCapture(str(path))
                try:
                    for frame in sorted((r for r in frames if r['match_id']==mid),key=lambda r:r['frame']):
                        capture.set(cv2.CAP_PROP_POS_FRAMES,frame['frame']); ok,image=capture.read()
                        if not ok: raise ValueError('Missing development frame')
                        raw,_,ratio,pad=raw_prediction(model,image); pred=saved['pred']
                        xywh=raw[0,:4].T; boxes=np.concatenate((xywh[:,:2]-xywh[:,2:]/2,xywh[:,:2]+xywh[:,2:]/2),axis=1); scores=raw[0,6]
                        key=(mid,frame['frame'])
                        if key in empty_keys: empty.append((boxes.copy(),scores.copy()))
                        players=frame['players']
                        if not players: continue
                        truth=np.asarray([p['box'] for p in players],dtype=np.float32); truth[:,[0,2]]-=160; truth*=1.5*ratio; truth+=np.asarray([pad[0],pad[1],pad[0],pad[1]])
                        labels=torch.tensor([[[p['team'] if p['team'] is not None else 2] for p in players]],dtype=torch.float32)
                        anchors,strides=make_anchors(pred['feats'],head.stride,.5)
                        with torch.inference_mode(): assigned=assigner(pred['scores'].permute(0,2,1).sigmoid(),torch.from_numpy(boxes)[None],anchors*strides,labels,torch.from_numpy(truth)[None],torch.ones(1,len(players),1))
                        fg=assigned[3][0].cpu().numpy(); gt_index=assigned[4][0].cpu().numpy(); mass=assigned[2][0].amax(-1).cpu().numpy(); levels=strides[:,0].cpu().numpy()
                        for index,player in enumerate(players):
                            quality=ious(boxes,truth[index]); target_fg=fg & (gt_index==index)
                            record=dict(match_id=mid,frame=frame['frame'],player_id=player['id'],team=player['team'],best_iou=float(quality.max(initial=0)),best_presence_iou30=float(scores[quality>=.3].max(initial=0)),levels=[dict(stride=int(stride),positive_anchors=int((target_fg & (levels==stride)).sum()),target_mass=float(mass[target_fg & (levels==stride)].sum())) for stride in head.stride.tolist()])
                            eid=episodes.get((*key,player['id']))
                            if eid:
                                record['episode_id']=eid; record['feature_path']=[2,24,25,26]; record['p2_feature_shape']=list(features[3].shape); record['p2_feature_rms']=float(features[3].float().square().mean().sqrt())
                                first_observations.append((record,boxes.copy(),scores.copy(),quality.copy()))
                            rows.append(record)
                finally: capture.release()
        finally:
            for hook in hooks: hook.remove()
    threshold=threshold_at_empty_budget(empty,.05)
    for record,boxes,scores,quality in first_observations:
        keep=canonical_nms(boxes,scores,threshold); record['strict_first']=bool((quality[keep]>=.3).any()); record['missed_first']=not record['strict_first']
    return dict(schema_version=1,mode='sealed-development',seal_digest=seal['dataset_digest'],weights_sha256=fingerprint(weights),backend='cpu-fp32',threshold=threshold,threshold_source='development empty only',empty_frames=len(empty),budget=.05,assignment=dict(alpha=.5,beta=6.,topk=10,strides=[8,16,32,4]),samples=rows,limitation='Assignment and feature-path diagnostic; no causal improvement claim. Frozen whitelist must not expand.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('command',choices=['audit']); parser.add_argument('--weights',type=Path,required=True); parser.add_argument('--output',type=Path,required=True)
    for name in ('annotations','splits','media'): parser.add_argument('--'+name,type=Path)
    args=parser.parse_args()
    if any((args.annotations,args.splits,args.media)) and not all((args.annotations,args.splits,args.media)): parser.error('Annotated mode requires --annotations --splits --media together')
    report=annotated_audit(args.weights,args.annotations,args.splits,args.media) if args.annotations else inspect_v18(args.weights)
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(report,indent=2)+'\n'); print('PASS:',report['mode'])
