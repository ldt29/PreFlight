"""Calibrate an RGB depth prediction using policy-visible calibrated stereo."""
import cv2
import numpy as np

def stereo_matches(rgb1,rgb2,K1,K2,E1,E2,*,ratio=.7,max_epipolar_px=2.,mutual=False,min_angle_deg=0.):
    K1,K2,E1,E2=map(lambda x:np.asarray(x,float),(K1,K2,E1,E2))
    if K1.shape!=(3,3) or K2.shape!=(3,3) or E1.shape!=(3,4) or E2.shape!=(3,4):raise ValueError('invalid stereo calibration')
    if not 0<ratio<1 or max_epipolar_px<=0 or not 0<=min_angle_deg<90:raise ValueError('invalid stereo matching thresholds')
    sift=cv2.SIFT_create(nfeatures=2500)
    k1,d1=sift.detectAndCompute(cv2.cvtColor(rgb1,cv2.COLOR_RGB2GRAY),None)
    k2,d2=sift.detectAndCompute(cv2.cvtColor(rgb2,cv2.COLOR_RGB2GRAY),None)
    if d1 is None or d2 is None or len(d2)<2 or (mutual and len(d1)<2):return np.empty((0,2)),np.empty(0)
    pairs=cv2.BFMatcher().knnMatch(d1,d2,k=2)
    matches=[a for pair in pairs if len(pair)==2 for a,b in [pair] if a.distance<ratio*b.distance]
    if mutual:
        reverse=cv2.BFMatcher().knnMatch(d2,d1,k=2)
        reverse_pairs={(a.queryIdx,a.trainIdx) for pair in reverse if len(pair)==2 for a,b in [pair] if a.distance<ratio*b.distance}
        matches=[m for m in matches if (m.trainIdx,m.queryIdx) in reverse_pairs]
    if not matches:return np.empty((0,2)),np.empty(0)
    x1=np.asarray([k1[m.queryIdx].pt for m in matches]);x2=np.asarray([k2[m.trainIdx].pt for m in matches])
    R1,t1=E1[:,:3],E1[:,3];R2,t2=E2[:,:3],E2[:,3];R=R2@R1.T;t=t2-R@t1
    tx=np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]]);F=np.linalg.inv(K2).T@tx@R@np.linalg.inv(K1)
    h1=np.c_[x1,np.ones(len(x1))];h2=np.c_[x2,np.ones(len(x2))];l2=(F@h1.T).T;l1=(F.T@h2.T).T
    error=np.sum(h2*l2,axis=1)**2/(l1[:,0]**2+l1[:,1]**2+l2[:,0]**2+l2[:,1]**2+1e-12)
    x1,x2=x1[error<max_epipolar_px**2],x2[error<max_epipolar_px**2]
    if not len(x1):return np.empty((0,2)),np.empty(0)
    h=cv2.triangulatePoints(K1@E1,K2@E2,x1.T,x2.T).T;valid=np.abs(h[:,3])>1e-8
    points=np.zeros((len(h),3));points[valid]=h[valid,:3]/h[valid,3,None]
    z1=(R1@points.T+t1[:,None])[2];z2=(R2@points.T+t2[:,None])[2]
    valid &= np.isfinite(z1)&np.isfinite(z2)&(z1>.05)&(z1<20)&(z2>.05)&(z2<20)
    if min_angle_deg:
        c1=-R1.T@t1;c2=-R2.T@t2;v1=points-c1;v2=points-c2
        cosine=np.sum(v1*v2,axis=1)/(np.linalg.norm(v1,axis=1)*np.linalg.norm(v2,axis=1)+1e-12)
        valid &= cosine < np.cos(np.deg2rad(min_angle_deg))
    return x1[valid],z1[valid]

def correction(model_depth,xy,stereo_depth,*,minimum=3):
    """Return robust stereo/model depth ratio, or None when unsupported."""
    depth=np.asarray(model_depth,float);xy=np.asarray(xy,float).reshape(-1,2);z=np.asarray(stereo_depth,float)
    if z.shape!=(len(xy),):raise ValueError('mismatched stereo samples')
    pixels=np.rint(xy).astype(int);x,y=pixels[:,0],pixels[:,1]
    inside=(x>=0)&(x<depth.shape[1])&(y>=0)&(y<depth.shape[0])&np.isfinite(z)&(z>0)
    x,y,z=x[inside],y[inside],z[inside];pred=depth[y,x];ok=np.isfinite(pred)&(pred>0);ratios=z[ok]/pred[ok]
    if len(ratios)<minimum:return None
    med=float(np.median(ratios));mad=float(np.median(np.abs(ratios-med)))
    good=ratios[np.abs(ratios-med)<=max(.1*med,3*mad)]
    if len(good)<minimum or not .1<=med<=10:return None
    return {'factor':float(np.median(good)),'matches':int(len(ratios)),'inliers':int(len(good)),'relative_mad':mad/max(med,1e-12)}
