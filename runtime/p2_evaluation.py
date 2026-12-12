import math
import numpy as np
from p2_model import canonical_nms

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
