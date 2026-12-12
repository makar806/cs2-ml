"""Callable batched offline point inference;frozen detector outputs preserved."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import copy
from pathlib import Path
import numpy as np
import torch
from point_model import Config,HeatmapPointNet
from point_data import prepare,sha,WEIGHT_SHA,THRESHOLD

class PointLocalizer:
    def __init__(self,checkpoint=None,device='cpu',model=None,config=None):
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.use_deterministic_algorithms(True)
        self.device=torch.device(device);self.checkpoint_sha256=None
        if checkpoint is not None:
            state=torch.load(checkpoint,map_location='cpu',weights_only=True)
            if state['format']!='v18-visible-point-v1' or state['detector_weights_sha256']!=WEIGHT_SHA or state['detector_threshold']!=THRESHOLD:raise ValueError('Checkpoint contract mismatch')
            self.config=Config(**state['config']);self.model=HeatmapPointNet(self.config.width)
            self.model.load_state_dict(state['state_dict'],strict=True);self.metadata=state['metadata'];self.checkpoint_sha256=sha(checkpoint)
        else:
            self.config=config or Config();self.model=model or HeatmapPointNet(self.config.width);self.metadata={}
        self.model.to(self.device).float().eval()

    @torch.inference_mode()
    def predict_detections(self,bgr,detections):
        """One forward for all valid ROIs of a frame.No masks/labels required.

        Input uint8 BGR plus list of frozen records containing box_xyxy,score,
        optional center_xy/fallback_xy.Other fields remain exactly unchanged.
        Output adds point_xy,point_method,point_peak(sigmoid diagnostic only).
        No detection filtering,score thresholding,NMS or detector call occurs.
        """
        if bgr.ndim!=3 or bgr.shape[2]!=3 or bgr.dtype!=np.uint8:raise ValueError('Expected uint8 BGR')
        result=copy.deepcopy(detections)
        if not result:return result
        tensors=[];plans=[]
        for i,d in enumerate(result):
            b=d['box_xyxy'];fallback=d.get('fallback_xy',d.get('center_xy',[(b[0]+b[2])/2,(b[1]+b[3])/2]))
            if len(fallback)!=2 or not np.isfinite(fallback).all():raise ValueError('Nonfinite fallback')
            d.update(point_xy=list(map(float,fallback)),point_method='fallback_invalid_crop',point_peak=None)
            try:x,_,eligible,win=prepare(bgr,b,self.config)
            except ValueError:continue
            if not eligible.any():d['point_method']='fallback_no_grid_point';continue
            tensors.append(x);plans.append((i,eligible,win))
        if tensors:
            heat=self.model(torch.stack(tensors).to(self.device)).cpu().numpy()
            for h,(i,eligible,(left,top,right,bottom)) in zip(heat,plans):
                if not np.isfinite(h).all():result[i]['point_method']='fallback_nonfinite_heatmap';continue
                row,col=np.unravel_index(np.argmax(np.where(eligible,h,-np.inf)),h.shape)
                s=self.config.size;pt=[left+(float(col)+.5)*(right-left)/s,top+(float(row)+.5)*(bottom-top)/s]
                result[i].update(point_xy=pt,point_method='learned_heatmap',point_peak=float(1/(1+np.exp(-np.clip(h[row,col],-80,80)))))
        return result

    __call__=predict_detections
