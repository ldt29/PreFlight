"""Conservative revocation from tracked hand/surface separation, not drop truth."""
import math

class GraspConflict:
    def __init__(self):self.reset()
    def reset(self):self.streak=0
    def update(self,track):
        scope='tracked visual/depth hypothesis; not proof of a physical drop'
        if not isinstance(track,dict) or track.get('status')!='tracked':
            self.reset();return {'revoke':True,'reason':'tracking_lost','scope':scope}
        try:
            distance=float(track['surface_hand_m']);residual=float(track['mismatch_m'])
            if not math.isfinite(distance) or not math.isfinite(residual) or distance<0 or residual<0:raise ValueError('invalid')
        except (KeyError,TypeError,ValueError):
            self.reset();return {'revoke':True,'reason':'invalid_tracking_geometry','scope':scope}
        conflict=distance>.12 or residual>.05
        self.streak=self.streak+1 if conflict else 0
        return {'revoke':self.streak>=2,'reason':'repeated_spatial_conflict' if conflict else 'no_spatial_conflict','streak':self.streak,'scope':scope}
