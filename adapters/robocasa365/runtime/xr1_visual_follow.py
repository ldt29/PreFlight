"""Conservative, observation-only RGB-D motion hypothesis; no grasp oracle."""
import cv2
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from xr1_single_view_depth import surface_from_depth

class VisualFollow:
    def __init__(self, clip, evidence_dir=None):
        self.clip=clip
        self.evidence_dir=Path(evidence_dir) if evidence_dir is not None else None
        if self.evidence_dir is not None:self.evidence_dir.mkdir(parents=True,exist_ok=False)
        self.state=None
        self.positives=0

    def record(self, kind, step, side, rgb, depth, base, quat, ee, **extra):
        if self.evidence_dir is None:return
        path=self.evidence_dir/('%06d_%s.npz'%(step,kind))
        with path.open('xb') as f:np.savez_compressed(f,rgb=np.asarray(rgb),depth=np.asarray(depth))
        row={'kind':kind,'step':int(step),'side':side,'file':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
             'base':np.asarray(base,float).tolist(),'quat':np.asarray(quat,float).tolist(),'ee':np.asarray(ee,float).tolist(),
             'clip':list(self.clip),**extra}
        with (self.evidence_dir/'manifest.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')

    def reset(self):
        self.state=None
        self.positives=0

    def _surface(self, side, pixel192, depth, ee, hand_quat):
        if side != "wrist": return surface_from_depth(side,pixel192,depth,*self.clip)
        from xr1_wrist_depth import project
        return project(pixel192,depth,*self.clip,ee,hand_quat,camera_offset_from_site_hand=[.05,0.,-.097],camera_quat_hand_xyzw=[.707107,.707107,0.,0.],fovy_deg=75.)

    def seed(self, side, pixel192, rgb, depth, base, quat, ee, step, hand_quat=None):
        try:
            geo=self._surface(side,pixel192,depth,ee,hand_quat)
            rot=Rotation.from_quat(quat); base=np.asarray(base,float)
            point=base+rot.apply(geo['xyz_base']); hand=base+rot.apply(ee)
            self.state={'side':side,'pixel':np.asarray(pixel192,float)*256/192,'anchor_pixel':np.asarray(pixel192,float)*256/192,
                        'gray':cv2.cvtColor(np.asarray(rgb,dtype=np.uint8),cv2.COLOR_RGB2GRAY),
                        'anchor_rgb':np.asarray(rgb,dtype=np.uint8).copy(),'last_rgb':np.asarray(rgb,dtype=np.uint8).copy(),
                        'anchor_point':point,'anchor_hand':hand,'anchor_step':step,'step':step,'was_eligible':False}
            self.positives=0
            self.record('seed',step,side,rgb,depth,base,quat,ee,pixel192=np.asarray(pixel192,float).tolist(),hand_quat=None if hand_quat is None else np.asarray(hand_quat,float).tolist())
            return True
        except (ValueError,TypeError,cv2.error):
            self.reset();return False

    def observe(self, rgb, depth, base, quat, ee, step, closed, width, hand_quat=None):
        s=self.state
        if s is None:return {'status':'no_track'}
        self.record('observe',step,s['side'],rgb,depth,base,quat,ee,closed=bool(closed),width=float(width),hand_quat=None if hand_quat is None else np.asarray(hand_quat,float).tolist())
        if step <= s['step'] or step-s['step']>16:
            self.reset();return {'status':'stale_or_missing_frame'}
        img=np.asarray(rgb,dtype=np.uint8); gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
        if np.array_equal(gray,s['gray']):
            self.reset();return {'status':'identical_frame'}
        old=s['pixel'].astype(np.float32).reshape(1,1,2)
        try:
            new,ok,_=cv2.calcOpticalFlowPyrLK(s['gray'],gray,old,None)
            if new is None or not bool(ok[0,0]):raise ValueError('forward_track_lost')
            back,ok2,_=cv2.calcOpticalFlowPyrLK(gray,s['gray'],new,None)
            if back is None or not bool(ok2[0,0]):raise ValueError('backward_track_lost')
            fb=float(np.linalg.norm(back-old));px=new.reshape(2)
            if fb>1.0 or not np.isfinite(px).all():raise ValueError('track_inconsistent')
            geo=self._surface(s['side'],px*192/256,depth,ee,hand_quat)
            rot=Rotation.from_quat(quat);base=np.asarray(base,float)
            point=base+rot.apply(geo['xyz_base']);hand=base+rot.apply(ee)
            # Separate anchor for a narrow grasp possibly established before tracking started.
            # This only triggers a visual review; it does not confirm contact.
            lateral_eligible=bool(closed and width>=.006)
            if not lateral_eligible or not s.get('lateral_was_eligible',False):
                s['lateral_anchor_hand']=hand.copy();s['lateral_anchor_point']=point.copy();s['lateral_anchor_step']=step
            s['lateral_was_eligible']=lateral_eligible
            lh=hand-s['lateral_anchor_hand'];lp=point-s['lateral_anchor_point']
            lres=float(np.linalg.norm(lp-lh));ldist=float(np.linalg.norm(point-hand))
            lateral=bool(lateral_eligible and np.linalg.norm(lh)>.02 and np.linalg.norm(lp)>.02 and lres<.02 and ldist<.08)
            eligible=bool(closed and width>=.014)
            if not eligible or not s['was_eligible']:
                s['anchor_hand']=hand.copy();s['anchor_point']=point.copy();s['anchor_step']=step;s['anchor_rgb']=img.copy();s['anchor_pixel']=px.copy()
                self.positives=0
            s['was_eligible']=eligible
            delta=hand-s['anchor_hand'];obj=point-s['anchor_point']
            mismatch=float(np.linalg.norm(obj-delta));dist=float(np.linalg.norm(point-hand))
            hypothesis=bool(eligible and delta[2]>.015 and obj[2]>.010 and mismatch<.025 and dist<.15)
            row={'status':'tracked','fb_px':fb,'point_256':px.tolist(),'hand_delta_m':delta.tolist(),
                 'surface_delta_m':obj.tolist(),'surface_base':list(geo['xyz_base']),'mismatch_m':mismatch,'surface_hand_m':dist,
                 'motion_hypothesis':hypothesis,'eligible':eligible,'anchor_step':s.get('anchor_step',s['step']),
                 'lateral_motion_hypothesis':lateral,'lateral_eligible':lateral_eligible,'lateral_anchor_step':s['lateral_anchor_step'],
                 'lateral_hand_delta_m':lh.tolist(),'lateral_surface_delta_m':lp.tolist(),'lateral_residual_m':lres}
            s['review_previous_rgb']=s['last_rgb'];s['review_previous_pixel']=old.reshape(2).copy();s['last_rgb']=img.copy()
            s['gray']=gray;s['pixel']=px;s['step']=step
            return row
        except (ValueError,TypeError,cv2.error) as e:
            self.reset();return {'status':'track_rejected','reason':str(e)}

    def review(self, result):
        # Two independent fresh, affirmative checks; any ambiguity resets the streak.
        valid=all(type(result.get(k)) is bool and result[k] for k in ('same_object','held_by_gripper','off_support'))
        self.positives=self.positives+1 if valid else 0
        return self.positives>=2
