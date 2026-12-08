"""Conservative image-space motion hint, never an identity or grasp decision."""
import numpy as np

def track_hint(previous_rgb, current_rgb, previous_xy):
    import cv2
    try:
        a=np.asarray(previous_rgb); b=np.asarray(current_rgb); p=np.asarray(previous_xy,dtype=float)
        if a.dtype!=np.uint8 or b.dtype!=np.uint8 or a.shape!=b.shape or a.ndim!=3 or a.shape[2]!=3 or p.shape!=(2,) or not np.isfinite(p).all():
            raise ValueError('invalid_observation')
        h,w=a.shape[:2]
        if not (0<=p[0]<w and 0<=p[1]<h): raise ValueError('invalid_seed')
        a=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY);b=cv2.cvtColor(b,cv2.COLOR_RGB2GRAY)
        m=np.zeros((h,w),np.uint8);cv2.circle(m,(int(round(p[0])),int(round(p[1]))),36,255,-1)
        features=cv2.goodFeaturesToTrack(a,maxCorners=40,qualityLevel=.01,minDistance=4,mask=m)
        if features is None or len(features)<5:return {'status':'unavailable','reason':'insufficient_features'}
        forward,s1,_=cv2.calcOpticalFlowPyrLK(a,b,features,None)
        if forward is None:return {'status':'unavailable','reason':'forward_flow_failed'}
        back,s2,_=cv2.calcOpticalFlowPyrLK(b,a,forward,None)
        if back is None:return {'status':'unavailable','reason':'backward_flow_failed'}
        xy=features[:,0,:];f=forward[:,0,:];r=back[:,0,:]
        good=(s1[:,0]>0)&(s2[:,0]>0)&np.isfinite(f).all(axis=1)&(np.linalg.norm(r-xy,axis=1)<=1.5)
        delta=(f-xy)[good]
        if len(delta)<5:return {'status':'unavailable','reason':'insufficient_consistent_flow'}
        med=np.median(delta,axis=0); spread=float(np.median(np.linalg.norm(delta-med,axis=1)))
        if spread>6 or float(np.linalg.norm(med))>100:return {'status':'unavailable','reason':'unstable_flow'}
        if float(np.linalg.norm(med))<1.0:return {'status':'unavailable','reason':'motion_below_pixel_threshold','scope':'a stationary background can dominate local flow; not proof the target is stationary'}
        # Reject motion that is indistinguishable from surrounding image flow.
        background=np.full((h,w),255,np.uint8)
        cv2.circle(background,(int(round(p[0])),int(round(p[1]))),55,0,-1)
        bg=cv2.goodFeaturesToTrack(a,maxCorners=80,qualityLevel=.01,minDistance=6,mask=background)
        if bg is None or len(bg)<8:return {'status':'unavailable','reason':'insufficient_background_features'}
        bgf,bs1,_=cv2.calcOpticalFlowPyrLK(a,b,bg,None)
        if bgf is None:return {'status':'unavailable','reason':'background_forward_failed'}
        bgr,bs2,_=cv2.calcOpticalFlowPyrLK(b,a,bgf,None)
        if bgr is None:return {'status':'unavailable','reason':'background_backward_failed'}
        bgxy=bg[:,0,:];bgf=bgf[:,0,:];bgr=bgr[:,0,:]
        valid=(bs1[:,0]>0)&(bs2[:,0]>0)&np.isfinite(bgf).all(axis=1)&(np.linalg.norm(bgr-bgxy,axis=1)<=1.5)
        bg_delta=(bgf-bgxy)[valid]
        if len(bg_delta)<8:return {'status':'unavailable','reason':'insufficient_consistent_background'}
        bg_med=np.median(bg_delta,axis=0)
        bg_spread=float(np.median(np.linalg.norm(bg_delta-bg_med,axis=1)))
        if bg_spread>6:return {'status':'unavailable','reason':'unstable_background'}
        if float(np.linalg.norm(med-bg_med))<1.5:
            return {'status':'unavailable','reason':'matches_background_motion','scope':'local flow is indistinguishable from background; not proof the target is static'}
        point=p+med
        if not (0<=point[0]<w and 0<=point[1]<h):return {'status':'unavailable','reason':'out_of_view'}
        return {'status':'unverified_hint','point_xy':[round(float(x),2) for x in point],'flow_xy':[round(float(x),2) for x in med],'consistent_features':int(len(delta)),'median_spread_px':round(spread,2),'background_flow_xy':[round(float(x),2) for x in bg_med],'scope':'image motion near previous visual hypothesis; not identity, object motion, grasp, contact, or safety proof'}
    except (ValueError,TypeError,cv2.error):
        return {'status':'unavailable','reason':'invalid_or_failed_flow'}
