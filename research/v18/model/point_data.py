"""One shared coordinate/preprocessing implementation for train and infer."""
import hashlib,json,math
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

THRESHOLD=.21126407384872437
WEIGHT_SHA='8fded5609c51faa1b758c4b06f52d8a7e6a33f10e5677c072a40bc89a20ca677'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def resolve(path,base):
    p=Path(path);return p if p.is_absolute() else base/p

def window(box,shape,cfg,rng=None):
    h,w=shape[:2];x1,y1,x2,y2=map(float,box)
    if not np.isfinite(box).all() or x2<=x1 or y2<=y1:raise ValueError('Invalid box')
    cx=(x1+x2)/2;cy=(y1+y2)/2;bw=x2-x1;bh=y2-y1;scale=cfg.context
    if rng is not None:
        cx+=rng.uniform(-cfg.window_jitter,cfg.window_jitter)*bw
        cy+=rng.uniform(-cfg.window_jitter,cfg.window_jitter)*bh
        scale*=rng.uniform(1-cfg.scale_jitter,1+cfg.scale_jitter)
    # Integer crop boundaries guarantee the same native mask/image transform.
    cw=max(cfg.min_side,bw*scale);ch=max(cfg.min_side,bh*scale)
    left=max(0,int(math.floor(cx-cw/2)));top=max(0,int(math.floor(cy-ch/2)))
    right=min(w,int(math.ceil(cx+cw/2)));bottom=min(h,int(math.ceil(cy+ch/2)))
    if right<=left or bottom<=top:raise ValueError('Box does not overlap image')
    return left,top,right,bottom

def prepare(bgr,box,cfg,rng=None,mask=None):
    if bgr.ndim!=3 or bgr.shape[2]!=3 or bgr.dtype!=np.uint8:raise ValueError('Expected uint8 BGR')
    left,top,right,bottom=window(box,bgr.shape,cfg,rng);s=cfg.size
    rgb=cv2.resize(bgr[top:bottom,left:right,::-1],(s,s),interpolation=cv2.INTER_LINEAR).astype(np.float32)/255
    x=left+(np.arange(s,dtype=np.float32)+.5)*(right-left)/s
    y=top+(np.arange(s,dtype=np.float32)+.5)*(bottom-top)/s
    xx,yy=np.meshgrid(x,y);x1,y1,x2,y2=map(float,box)
    eligible=(xx>=x1)&(xx<=x2)&(yy>=y1)&(yy<=y2)
    relx=(xx-(x1+x2)/2)/max(x2-x1,1e-6);rely=(yy-(y1+y2)/2)/max(y2-y1,1e-6)
    aspect=np.full((s,s),np.clip(math.log(max(x2-x1,1e-6)/max(y2-y1,1e-6)),-4,4)/4,np.float32)
    target=None if mask is None else cv2.resize(mask[top:bottom,left:right],(s,s),interpolation=cv2.INTER_AREA).astype(np.float32)
    if rng is not None:
        j=cfg.color_jitter
        rgb=(rgb-.5)*rng.uniform(1-j,1+j)+.5
        grey=(rgb*np.array([.299,.587,.114],np.float32)).sum(2,keepdims=True)
        rgb=grey+(rgb-grey)*rng.uniform(1-j,1+j)
        rgb=np.clip(rgb+rng.uniform(-j,j),0,1)
    tensor=np.concatenate([rgb.transpose(2,0,1),eligible[None].astype(np.float32),relx[None],rely[None],aspect[None]],0)
    if rng is not None and rng.random()<cfg.flip_probability:
        tensor=tensor[:,:,::-1].copy();tensor[4]*=-1
        eligible=eligible[:,::-1].copy()
        if target is not None:target=target[:,::-1].copy()
    return torch.from_numpy(np.ascontiguousarray(tensor)),target,eligible,(left,top,right,bottom)

def raster_mask(sample,shape,base):
    if sample.get('mask_path'):
        im=cv2.imread(str(resolve(sample['mask_path'],base)),cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim!=2 or im.shape!=shape[:2]:raise ValueError('Mask must be source-size grayscale')
        return (im>0).astype(np.float32)
    polys=sample.get('polygons')
    if not polys:raise ValueError('Matched target polygons or mask_path required')
    mask=np.zeros(shape[:2],np.uint8)
    for poly in polys:
        p=np.asarray(poly,np.float64)
        if p.ndim!=2 or p.shape[1]!=2 or len(p)<3 or not np.isfinite(p).all():raise ValueError('Invalid polygon')
        cv2.fillPoly(mask,[np.rint(p).astype(np.int32)],1)
    return mask.astype(np.float32)

class FrozenSamples:
    """Authenticate original frame pixels and a specific immutable detection."""
    def __init__(self,path,supervised=False):
        self.path=Path(path).resolve();self.base=self.path.parent;self.manifest=read(self.path)
        if self.manifest.get('schema_version')!=1:raise ValueError('Unsupported manifest schema')
        self.split=self.manifest['split'];self.samples=self.manifest['samples'];self.supervised=supervised
        if supervised and self.split not in ('train','dev','smoke'):raise ValueError('Only TRAIN/DEV supervision allowed')
        ids=[r['id'] for r in self.samples]
        if len(set(ids))!=len(ids) or any(not isinstance(i,str) for i in ids):raise ValueError('Unique string sample IDs required')
        actual={r['match_id'] for r in self.samples}
        self.match_ids=set(self.manifest.get('match_ids',actual))
        if not actual<=self.match_ids or any(type(i)!=int for i in self.match_ids):raise ValueError('Invalid declared match IDs')
        self.verified_predictions={}
    @lru_cache(maxsize=8)
    def image(self,path):
        p=Path(path)
        if p.suffix.lower() not in ('.png','.bmp','.tif','.tiff'):raise ValueError('Use lossless original image')
        im=cv2.imread(str(p),cv2.IMREAD_COLOR)
        if im is None:raise ValueError('Cannot decode '+str(p))
        return im
    @lru_cache(maxsize=8)
    def prediction(self,path):
        v=read(path)
        if v['weights_sha256']!=WEIGHT_SHA or v['threshold']!=THRESHOLD:raise ValueError('Frozen V18 weight/threshold mismatch')
        self.verified_predictions[path]=sha(path);return v
    def item(self,index):
        r=self.samples[index];mid=r['match_id'];frame=r['frame']
        if type(mid)!=int or type(frame)!=int or frame<0:raise ValueError('Integer match/frame required')
        pp=str(resolve(r['prediction_file'],self.base).resolve());v=self.prediction(pp)
        if self.verified_predictions[pp]!=r['prediction_sha256']:raise ValueError('Frozen prediction SHA mismatch')
        o=v['observations'][f'{mid}:{frame}'];d=o['detections'][r['detection_index']]
        if d['score']<THRESHOLD or d['center_xy']!=[(d['box_xyxy'][0]+d['box_xyxy'][2])/2,(d['box_xyxy'][1]+d['box_xyxy'][3])/2]:raise ValueError('Invalid frozen detection')
        im=self.image(str(resolve(r['image_path'],self.base).resolve()))
        if hashlib.sha256(im.tobytes()).hexdigest()!=o['image_sha256']:raise ValueError('Image differs from frozen decoded source')
        return r,im,d,raster_mask(r,im.shape,self.base) if self.supervised else None

class PointDataset(Dataset):
    def __init__(self,source,cfg,augment=False):self.source=source;self.cfg=cfg;self.augment=augment
    def __len__(self):return len(self.source.samples)
    def __getitem__(self,index):
        r,im,d,mask=self.source.item(index)
        # NumPy global RNG is seeded by fixed recipe;workers0 preserves replay.
        x,target,eligible,_=prepare(im,d['box_xyxy'],self.cfg,np.random if self.augment else None,mask)
        if target is None or not np.any((target>0)&eligible):raise ValueError('No target inside frozen box: '+r['id'])
        return x,torch.from_numpy(target.copy()),torch.from_numpy(eligible.copy())
