"""Coordinate/augmentation/frozen-record checks meaningful for this experiment."""
import unittest,copy
import numpy as np
import torch
from dataclasses import replace
from point_data import prepare
from point_model import Config,HeatmapPointNet
from point_runtime import PointLocalizer

class PointTests(unittest.TestCase):
    def test_exact_pixel_center_and_box_eligibility(self):
        cfg=replace(Config(),size=32,min_side=0,context=1.)
        im=np.zeros((80,100,3),np.uint8);mask=np.zeros((80,100),np.float32);mask[20:40,30:50]=1
        x,target,eligible,win=prepare(im,[30,20,50,40],cfg,mask=mask)
        self.assertEqual(win,(30,20,50,40));self.assertTrue(eligible.all());self.assertTrue((target==1).all())
        self.assertEqual(tuple(x.shape),(7,32,32))
    def test_mirror_follows_pixels_mask_and_coordinates(self):
        cfg=replace(Config(),size=32,min_side=0,context=1.,window_jitter=0,scale_jitter=0,color_jitter=0,flip_probability=1.)
        im=np.zeros((40,60,3),np.uint8);im[:,10:20,2]=255
        mask=np.zeros((40,60),np.float32);mask[5:15,10:20]=1
        plain,t,e,w=prepare(im,[10,5,50,35],cfg,mask=mask)
        aug,at,ae,aw=prepare(im,[10,5,50,35],cfg,np.random.RandomState(9),mask)
        self.assertEqual(w,aw);self.assertTrue(np.array_equal(at,t[:,::-1]));self.assertTrue(np.array_equal(ae,e[:,::-1]))
        expected=plain.numpy()[:,:,::-1].copy();expected[4]*=-1
        self.assertTrue(np.array_equal(aug.numpy(),expected))
    def test_all_rois_one_forward_and_preserve_every_field(self):
        net=HeatmapPointNet();calls=[];hook=net.register_forward_hook(lambda *args:calls.append(1))
        runtime=PointLocalizer(model=net,config=Config(),device='cpu')
        im=np.zeros((720,1280,3),np.uint8)
        ds=[dict(box_xyxy=[160.,100.,200.,200.],score=.8,center_xy=[180.,150.],head_xy=[181.,110.]),
            dict(box_xyxy=[800.,350.,850.,450.],score=.4,center_xy=[825.,400.])]
        before=copy.deepcopy(ds);out=runtime(im,ds)
        self.assertEqual(ds,before);self.assertEqual(len(calls),1)
        for d,orig in zip(out,before):
            self.assertTrue(all(d[k]==v for k,v in orig.items()));x,y=d['point_xy'];a,b,c,e=d['box_xyxy']
            self.assertTrue(a<=x<=c and b<=y<=e)
        self.assertEqual(runtime(im,[]),[]);self.assertEqual(len(calls),1);hook.remove()

if __name__=='__main__':unittest.main()
