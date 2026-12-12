"""Small conditional RGB foreground heatmap;no detector parameters."""
from dataclasses import dataclass,asdict
import torch
from torch import nn
from torch.nn import functional as F

@dataclass(frozen=True)
class Config:
    size:int=128
    context:float=1.5
    min_side:float=24.
    width:int=16
    seed:int=42
    epochs:int=20
    batch_size:int=16
    lr:float=.001
    weight_decay:float=.0001
    flip_probability:float=.5
    window_jitter:float=.05
    scale_jitter:float=.10
    color_jitter:float=.10
    def dict(self):return asdict(self)

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU(),
                         nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU())

class HeatmapPointNet(nn.Module):
    def __init__(self,width=16):
        super().__init__();self.enc1=block(7,width);self.enc2=block(width,width*2)
        self.bottom=block(width*2,width*4);self.dec2=block(width*6,width*2)
        self.dec1=block(width*3,width);self.head=nn.Conv2d(width,1,1)
    def forward(self,x):
        a=self.enc1(x);b=self.enc2(F.avg_pool2d(a,2));c=self.bottom(F.avg_pool2d(b,2))
        d=self.dec2(torch.cat([F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1))
        return self.head(self.dec1(torch.cat([F.interpolate(d,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1)))[:,0]

def heatmap_loss(logits,target,eligible):
    """Dense target visibility plus probability mass inside visible body.

    Target is area coverage in[0,1];context/other players are negatives.
    Point term uses only locations eligible at inference(inside frozen box).
    """
    dims=(-2,-1);fg=target.sum(dims).clamp_min(1.)
    bg=(1-target).sum(dims).clamp_min(1.)
    ratio=(bg/fg).clamp(1,32)[:,None,None]
    bce=(F.binary_cross_entropy_with_logits(logits,target,reduction='none')*(1+target*(ratio-1))).mean()
    p=logits.sigmoid();dice=(1-(2*(p*target).sum(dims)+1)/(p.sum(dims)+target.sum(dims)+1)).mean()
    flat=logits.masked_fill(~eligible,-1e4).flatten(1)
    allowed=(target>0)&eligible
    if not bool(allowed.flatten(1).any(1).all()):raise ValueError('Target has no eligible visible location')
    point=(torch.logsumexp(flat,1)-torch.logsumexp(flat.masked_fill(~allowed.flatten(1),-1e4),1)).mean()
    return bce+.5*dice+.25*point,dict(bce=float(bce.detach()),dice=float(dice.detach()),point_mass=float(point.detach()))
