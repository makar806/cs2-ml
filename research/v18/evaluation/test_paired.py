import copy
import unittest
from paired import evaluate, V18_THRESHOLD, V18_WEIGHT_SHA

def fixture():
    ann={'threshold':V18_THRESHOLD,'episodes':[]}; obs={}
    for i in range(30):
        mid=str(9000000+i)
        ann['episodes'].append({'match_id':mid,'first':10,'earliest_deadline':10,'latest_deadline':11,'polygons':{'10':[[[0,0],[10,0],[10,10],[0,10]]],'11':[[[0,0],[10,0],[10,10],[0,10]]]},'empty_frames':[20,21,22,23,24]})
        for f in (10,11,20,21,22,23,24):
            b=[0,0,10,10]; sc=0.5; p=[5,5]; det={'box_xyxy':b,'score':sc,'center_xy':p}
            active=i==0 and f in (10,20)
            obs[f'{mid}:{f}']={'post_nms':True,'image_sha256':'test','boxes':[b] if active else [],'scores':[sc] if active else [],'center_xy':[p] if active else [],'detections':[det] if active else []}
    run={'threshold':V18_THRESHOLD,'weights_sha256':V18_WEIGHT_SHA,'observations':obs}
    reg={'v18_threshold':V18_THRESHOLD,'candidate_threshold':V18_THRESHOLD,'exclusions':{k:{'match_ids':[j],'provenance':'synthetic'} for k,j in [('train',1),('dev',2),('revealed30',3)]}}
    return ann,run,{'threshold':V18_THRESHOLD,'points':{k:copy.deepcopy(o['center_xy']) for k,o in obs.items()}},reg

class TestPaired(unittest.TestCase):
    def test_paired_and_fp(self):
        a,b,c,r=fixture(); result=evaluate(a,b,c,r)
        self.assertEqual(result['summary']['v18']['verdicts'],{'hit':1,'miss':29})
        self.assertEqual(result['summary']['candidate']['fp_frames'],1)
        self.assertEqual(result['summary']['candidate']['fp_boxes'],1)
        self.assertEqual(result['paired_verdicts'],{'hit->hit':1,'miss->miss':29})
    def test_deadline_and_uncertainty(self):
        a,b,c,r=fixture(); e=a['episodes'][0]; e['uncertain_body_frames']=[10]
        self.assertEqual(evaluate(a,b,c,r)['episodes'][0]['v18']['verdict'],'ambiguous')
        e['earliest_deadline']=e['latest_deadline']=None
        self.assertEqual(evaluate(a,b,c,r)['episodes'][0]['v18']['verdict'],'unmeasurable')
    def test_runtime_adapter(self):
        import hashlib, numpy as np
        from point_adapter import adapt_frame
        a,b,c,r=fixture(); image=np.zeros((2,2,3),dtype=np.uint8); o=b['observations']['9000000:10'];o['image_sha256']=hashlib.sha256(image.tobytes()).hexdigest()
        class Fake:
            def predict_detections(self,bgr,detections):
                for d in detections: d.update(point_xy=[1.0,2.0],point_method='mock',point_peak=0.1)
                return detections
        self.assertEqual(adapt_frame(o,image,Fake()),[[1.0,2.0]])
        class Bad(Fake):
            def predict_detections(self,bgr,detections):
                d=super().predict_detections(bgr,detections);d[0]['score']=0.99;return d
        with self.assertRaises(ValueError): adapt_frame(o,image,Bad())
    def test_invariants(self):
        a,b,c,r=fixture(); r['exclusions']['train']['match_ids'].append(9000000)
        with self.assertRaises(ValueError): evaluate(a,b,c,r)
        a,b,c,r=fixture(); c['threshold']=0.99
        with self.assertRaises(ValueError): evaluate(a,b,c,r)
        a,b,c,r=fixture(); c['points']['9000000:10']=[]
        with self.assertRaises(ValueError): evaluate(a,b,c,r)
        a,b,c,r=fixture(); a['episodes'][0]['polygons'].pop('11')
        with self.assertRaises(ValueError): evaluate(a,b,c,r)
        a,b,c,r=fixture(); b['observations']['9000000:10']['detections']=[]
        with self.assertRaises(ValueError): evaluate(a,b,c,r)

if __name__=='__main__': unittest.main()
