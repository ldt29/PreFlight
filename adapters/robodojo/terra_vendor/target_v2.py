"""Experimental RGB-only task-part target tracking.

All depth inputs are produced by the supplied RGB model. Calibration artifacts
must be fitted and assessed on disjoint DEV episodes before use for gating.
"""
from collections import deque
import hashlib
from pathlib import Path
import numpy as np
SOURCE_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _point(xy, width, height):
    xy = np.asarray(xy, dtype=float)
    if xy.shape != (2,) or not np.isfinite(xy).all() or not (0 <= xy[0] < width and 0 <= xy[1] < height):
        raise ValueError('grounded point outside image')
    return xy


def refine(image, phrase, ground, segment, crop_fraction=0.45, part_keypoint=False, crop_min_size=512, coarse_phrase=None):
    """Ground full RGB, re-ground crop, then segment; callbacks never receive GT."""
    image = np.asarray(image)
    h, w = image.shape[:2]
    p = _point(ground(image, coarse_phrase or phrase), w, h)
    cw, ch = max(16, int(w * crop_fraction)), max(16, int(h * crop_fraction))
    x0, y0 = max(0, int(p[0]-cw/2)), max(0, int(p[1]-ch/2))
    x1, y1 = min(w, x0+cw), min(h, y0+ch)
    crop = image[y0:y1, x0:x1]
    # Upsampling helps the grounder process a small crop but cannot recover
    # detail absent from the original camera image.
    scale=max(1.,float(crop_min_size)/max(crop.shape[:2]))
    if scale>1:
        from PIL import Image
        crop=np.asarray(Image.fromarray(crop).resize((round(crop.shape[1]*scale),round(crop.shape[0]*scale)),Image.Resampling.BICUBIC))
    q = _point(ground(crop, phrase),crop.shape[1],crop.shape[0])
    q = q * [(x1-x0)/crop.shape[1],(y1-y0)/crop.shape[0]] + [x0,y0]
    if part_keypoint=='opening':
        # An opening is a mask hole, not the foreground mask centroid or a
        # raw language-model point. Try nearby foreground clicks because the
        # opening itself may be background; reject if no mask reveals a hole.
        import cv2
        delta=max(3.,.025*max(w,h));candidates=[]
        for shift in ((0,0),(delta,0),(-delta,0),(0,delta),(0,-delta)):
            click=np.clip(q+shift,[0,0],[w-1,h-1]);candidate,quality=segment(image,click);candidate=np.asarray(candidate,bool)
            if candidate.shape!=(h,w) or not np.isfinite(quality) or not candidate.any():continue
            contours,hierarchy=cv2.findContours(candidate.astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
            if hierarchy is None:continue
            for contour,tree in zip(contours,hierarchy[0]):
                if tree[3]<0:continue
                m=cv2.moments(contour)
                if m['m00']<4:continue
                center=np.array([m['m10']/m['m00'],m['m01']/m['m00']]);distance=float(np.linalg.norm(center-q))
                if distance<=max(cw,ch)/2:candidates.append((distance,center,candidate,float(quality)))
            if candidates:break
        if not candidates:raise ValueError('segmentation contains no identifiable target opening')
        _,selected,mask,score=min(candidates,key=lambda item:item[0]);method='mask_opening_centroid'
    else:
        mask,score=segment(image,q);mask=np.asarray(mask,dtype=bool)
        if mask.shape!=(h,w) or not np.isfinite(score) or not mask.any():raise ValueError('invalid segmentation')
        ys,xs=np.nonzero(mask);selected=np.array([xs.mean(),ys.mean()]);method='mask_centroid'
    return {'point_xy': selected, 'mask': mask, 'mask_score': float(score),
            'coarse_xy': p, 'refined_xy': q,'keypoint_method':method}


def backproject(xy, z, K, E):
    K, E = np.asarray(K, float), np.asarray(E, float)
    if K.shape != (3, 3) or E.shape != (3, 4) or not np.isfinite(K).all() or not np.isfinite(E).all() or not np.isfinite(z) or z <= 0:
        raise ValueError('invalid calibration or model depth')
    R = E[:, :3]
    if np.linalg.norm(R.T @ R - np.eye(3)) > 1e-3 or abs(np.linalg.det(R)-1) > 1e-3:
        raise ValueError('invalid rotation')
    ray = np.linalg.solve(K, np.r_[np.asarray(xy, float), 1.])
    if not np.isfinite(ray).all() or abs(ray[2])<1e-12:raise ValueError('invalid camera ray')
    return R.T @ (ray * (z / ray[2]) - E[:, 3])


def keypoint_surface_depth(depth, mask, xy):
    """Use nearby model-estimated material depth for an opening keypoint.

    This assumes the supplied mask actually denotes the requested part;
    foreground/background semantic validation remains the caller's job.
    """
    depth=np.asarray(depth,float);mask=np.asarray(mask,bool);xy=np.asarray(xy,float)
    if depth.shape!=mask.shape or depth.ndim!=2 or xy.shape!=(2,):raise ValueError('invalid keypoint depth input')
    ys,xs=np.nonzero(mask & np.isfinite(depth) & (depth>0))
    d2=(xs-xy[0])**2+(ys-xy[1])**2
    keep=(d2>=4)&(d2<=max(8.,.08*max(depth.shape))**2)
    order=np.argsort(d2[keep])[:32];vals=depth[ys[keep][order],xs[keep][order]]
    if len(vals)<4:raise ValueError('no nearby segmented material for keypoint')
    return float(np.median(vals))


def top_surface_point(depth, mask, K, E):
    """Robust world-up point from a segmented RGB-model depth map.

    The semantic identity of the mask is the caller's responsibility. This
    estimates the top of observed material; it is not a validated object part.
    """
    depth=np.asarray(depth,float);mask=np.asarray(mask,bool);K=np.asarray(K,float);E=np.asarray(E,float)
    if depth.ndim!=2 or mask.shape!=depth.shape or K.shape!=(3,3) or E.shape!=(3,4):raise ValueError('invalid top-surface input')
    # Validate camera convention, rotation, and depth by the normal backproject path.
    backproject([0,0],1.,K,E)
    ys,xs=np.nonzero(mask & np.isfinite(depth) & (depth>0))
    if len(xs)<12:raise ValueError('insufficient segmented material for top surface')
    rays=np.linalg.solve(K,np.stack([xs,ys,np.ones_like(xs)]));rays/=rays[2:3]
    points=(E[:,:3].T@(rays*depth[ys,xs]-E[:,3:4])).T
    heights=points[:,2];low,high=np.percentile(heights,[85,98]);top=points[(heights>=low)&(heights<=high)]
    if len(top)<4:raise ValueError('insufficient robust top-surface points')
    return np.median(top,axis=0)


class TargetTracker:
    """Recompute each chunk; fusion uses camera range and image-only quality.

    `views` maps names to RGB, K, and OpenCV world-to-camera extrinsic.
    `depth_model(rgb)` returns camera-z metric depth produced from RGB. A view
    can instead carry `rgb_model_depth_m` (e.g. stereo-scaled RGB model output).
    Callers must not substitute simulator or sensor depth. Confidence stays absent until an
    independently validated task/part calibrator is provided.
    """
    def __init__(self, ground, segment, depth_model, *, history=3, calibrator=None, bias_artifact=None):
        if history < 1: raise ValueError('history must be positive')
        self.ground, self.segment, self.depth_model = ground, segment, depth_model
        self.history = deque(maxlen=history)
        self.calibrator = calibrator
        self.bias_artifact = bias_artifact
        self._phrase = None

    def reset(self):
        self.history.clear()
        self._phrase = None

    def update(self, views, phrase, *, part_keypoint=False, ee_world=None, task=None, reference_definition=None, coarse_phrase=None, pipeline_signature=None, max_model_depth_m=None):
        if max_model_depth_m is not None:
            try:max_model_depth_m=float(max_model_depth_m)
            except (TypeError,ValueError) as exc:raise ValueError('invalid RGB-model depth limit') from exc
            if not np.isfinite(max_model_depth_m) or max_model_depth_m<=0:raise ValueError('invalid RGB-model depth limit')
        target = (phrase, part_keypoint, task, reference_definition, coarse_phrase, pipeline_signature, max_model_depth_m)
        if self._phrase is not None and self._phrase != target:
            self.history.clear()
        self._phrase = target
        proposals, rejected = [], {}
        for name, view in views.items():
            try:
                rgb = np.asarray(view['rgb'])
                loc = refine(rgb, phrase, self.ground, self.segment, part_keypoint=part_keypoint, coarse_phrase=coarse_phrase)
                if 'rgb_model_depth_m' in view:
                    depth=np.asarray(view['rgb_model_depth_m'],float)
                elif self.depth_model is not None:
                    depth=np.asarray(self.depth_model(rgb),float)
                else:raise ValueError('missing RGB-model depth')
                if depth.shape != rgb.shape[:2]: raise ValueError('depth/image shape mismatch')
                x, y = np.rint(loc['point_xy']).astype(int)
                x, y = min(x, depth.shape[1]-1), min(y, depth.shape[0]-1)
                if part_keypoint=='top_surface':
                    point=top_surface_point(depth,loc['mask'],view['intrinsic_K'],view['extrinsic_cv'])
                else:
                    z = keypoint_surface_depth(depth,loc['mask'],loc['point_xy']) if part_keypoint else float(depth[y, x])
                    point = backproject(loc['point_xy'], z, view['intrinsic_K'], view['extrinsic_cv'])
                E = np.asarray(view['extrinsic_cv'], float)
                camera_depth=float((E[:,:3]@point+E[:,3])[2])
                if max_model_depth_m is not None and camera_depth>max_model_depth_m:raise ValueError('RGB-model depth exceeds caller geometry bound')
                center = -E[:, :3].T @ E[:, 3]
                distance = float(np.linalg.norm(point-center))
                quality = max(0., min(1., loc['mask_score']))
                depth_weight=float(view.get('depth_weight',1.))
                if not np.isfinite(depth_weight) or not 0<=depth_weight<=1:raise ValueError('invalid RGB-model depth weight')
                weight = quality * depth_weight / max(distance**2, 0.01)
                if weight <= 0 or not np.isfinite(weight): raise ValueError('invalid weight')
                from target_v2_calibration import object_frame_from_mask
                try:frame=object_frame_from_mask(loc['mask'],depth,view['intrinsic_K'],view['extrinsic_cv'])
                except (ValueError,np.linalg.LinAlgError):frame=None
                proposals.append({'name':name, 'point':point, 'weight':weight, 'distance_m':distance, 'mask_score':quality,'object_frame':frame})
            except (ValueError, TypeError, KeyError, np.linalg.LinAlgError) as exc:
                rejected[name] = str(exc)
        if not proposals: raise ValueError('no valid RGB target estimate')
        points = np.stack([p['point'] for p in proposals])
        weights = np.array([p['weight'] for p in proposals]); weights /= weights.sum()
        fused = np.sum(points * weights[:, None], axis=0)
        self.history.append(fused)
        result = np.median(np.stack(self.history), axis=0)
        bias_applied=False
        if self.bias_artifact is not None and task is not None and reference_definition is not None and isinstance(pipeline_signature,str) and bool(pipeline_signature) and pipeline_signature==self.bias_artifact.get('pipeline_source_signature') and task==self.bias_artifact.get('task') and reference_definition==self.bias_artifact.get('reference_definition') and self.bias_artifact.get('target_v2_sha256')==SOURCE_SHA256 and self.bias_artifact.get('bias_validation',{}).get('verified') is True:
            bias=np.asarray(self.bias_artifact.get('bias_world_m'),float)
            if bias.shape!=(3,) or not np.isfinite(bias).all():raise ValueError('invalid validated bias')
            result=result-bias;bias_applied=True
        disagreement = float(np.max(np.linalg.norm(points-fused, axis=1)))
        features = {'max_view_disagreement_m':disagreement, 'view_count':len(proposals),
                    'ee_distance_m':None if ee_world is None else float(np.linalg.norm(result-np.asarray(ee_world, float))),
                    'min_mask_score':min(p['mask_score'] for p in proposals)}
        confidence = None
        # The DEV calibrator predicts the error of bias-corrected estimates.
        # Never attach that confidence to an uncorrected point.
        matches_bias=(self.calibrator is not None and isinstance(self.bias_artifact.get('task'),str) and isinstance(self.bias_artifact.get('reference_definition'),str) and getattr(self.calibrator,'task',None)==self.bias_artifact.get('task') and getattr(self.calibrator,'reference_definition',None)==self.bias_artifact.get('reference_definition') and getattr(self.calibrator,'target_v2_sha256',None)==SOURCE_SHA256 and getattr(self.calibrator,'pipeline_source_signature',None)==pipeline_signature) if bias_applied else False
        if bias_applied and matches_bias and getattr(self.calibrator, 'validated', False):
            confidence = self.calibrator(features)
        return {'point_world_m':result.tolist(), 'confidence':confidence, 'features':features,
                'views_used':[p['name'] for p in proposals], 'view_weights':weights.tolist(), 'rejected':rejected,
                'view_estimates':[{'name':p['name'],'point_world_m':p['point'].tolist(),'weight':float(weights[i]),'camera_range_m':p['distance_m'],'mask_score':p['mask_score']} for i,p in enumerate(proposals)],
                'object_frame':next((p['object_frame'] for p in sorted(proposals,key=lambda p:-p['weight']) if p['object_frame'] is not None),None),'bias_applied':bias_applied}
