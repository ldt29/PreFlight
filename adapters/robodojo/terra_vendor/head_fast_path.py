"""Experimental RGB head tracking of a previously localized static target.

The anchor, mask, calibration, and depth-derived world point must come from
policy-visible observations. No detector, model depth, or semantic review is
run here. Reset on an object-moving event or phase change. Reliability requires
separate validation; tracking success alone is not semantic confirmation.
"""
import math,time
import cv2,numpy as np

class HeadFastPath:
    def __init__(self,*,min_features=4,max_pixel_motion=2.5):
        if min_features<3 or max_pixel_motion<=0:raise ValueError('invalid tracking threshold')
        self.min_features=min_features;self.max_pixel_motion=max_pixel_motion;self.anchor=None
    def reset(self):self.anchor=None
    def prime(self,*,rgb,mask,K,E,point_world_m,target_id,confidence=None,expected_error_cm=None):
        image=np.asarray(rgb);mask=np.asarray(mask,bool);K=np.asarray(K,float);E=np.asarray(E,float);point=np.asarray(point_world_m,float)
        if image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8 or image.shape[0]>480 or image.shape[1]>640 or mask.shape!=image.shape[:2] or K.shape!=(3,3) or E.shape!=(3,4) or point.shape!=(3,) or not all(np.isfinite(v).all() for v in (K,E,point)) or not mask.any():raise ValueError('invalid anchor')
        cam=E[:,:3]@point+E[:,3]
        if cam[2]<=0:raise ValueError('target behind camera')
        xy=K@cam;xy=xy[:2]/xy[2];x,y=np.rint(xy).astype(int)
        if not (0<=x<image.shape[1] and 0<=y<image.shape[0]):raise ValueError('target outside head image')
        self.anchor={'gray':cv2.cvtColor(image,cv2.COLOR_RGB2GRAY),'mask':mask,'K':K.copy(),'E':E.copy(),'point':point.copy(),'target_id':target_id,'confidence':confidence,'expected_error_cm':expected_error_cm,'pixel':xy}
    def update(self,*,rgb,K,E,target_id,frame_id,static_scene,started_at):
        entry=time.monotonic()
        if not isinstance(started_at,(int,float)) or not math.isfinite(started_at) or started_at>entry:raise ValueError('invalid start')
        def fail(reason):
            self.reset();return {'status':'missing','pause_reason':reason,'latency_s':time.monotonic()-started_at}
        a=self.anchor
        if a is None or target_id!=a['target_id'] or static_scene is not True:return fail('phase unknown')
        image=np.asarray(rgb);K=np.asarray(K,float);E=np.asarray(E,float)
        if image.dtype!=np.uint8 or image.shape[:2]!=a['gray'].shape or image.ndim!=3 or image.shape[2]!=3 or K.shape!=(3,3) or E.shape!=(3,4) or not np.allclose(K,a['K'],atol=1e-3,rtol=0) or not np.allclose(E,a['E'],atol=1e-4,rtol=0):return fail('view disagreement')
        points=cv2.goodFeaturesToTrack(a['gray'],maxCorners=80,qualityLevel=.01,minDistance=4,mask=a['mask'].astype(np.uint8))
        if points is None or len(points)<self.min_features:return fail('no detection')
        gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY);nxt,status,_=cv2.calcOpticalFlowPyrLK(a['gray'],gray,points,None,winSize=(15,15),maxLevel=2)
        if nxt is None or status is None:return fail('no detection')
        back,bstatus,_=cv2.calcOpticalFlowPyrLK(gray,a['gray'],nxt,None,winSize=(15,15),maxLevel=2)
        if back is None or bstatus is None:return fail('no detection')
        good=(status.ravel()>0)&(bstatus.ravel()>0)&(np.linalg.norm(back.reshape(-1,2)-points.reshape(-1,2),axis=1)<1.5)
        if good.sum()<self.min_features:return fail('no detection')
        delta=nxt.reshape(-1,2)[good]-points.reshape(-1,2)[good];median=np.median(delta,axis=0);spread=float(np.median(np.linalg.norm(delta-median,axis=1)))
        if np.linalg.norm(median)>self.max_pixel_motion or spread>2.:return fail('view disagreement')
        a['gray']=gray
        return {'status':'current','frame_id':frame_id,'target_id':target_id,'point_world_m':a['point'].tolist(),'confidence':None,'expected_error_cm':None,'anchor_confidence':a['confidence'],'tracked_features':int(good.sum()),'pixel_motion':median.tolist(),'latency_s':time.monotonic()-started_at,'scope':'anchored static target; current head RGB flow check'}
