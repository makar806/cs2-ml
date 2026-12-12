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
