"""Direction-preserving final native correction bounds; no identity/safety verdict."""
import numpy as np


def bound(candidate,proposal,*,arm,paths):
 c=np.asarray(candidate);p=np.asarray(proposal)
 if c.shape!=p.shape or c.ndim!=2 or c.shape[1]!=14 or arm not in ('left','right') or not np.isfinite([c,p]).all():raise ValueError('finite native candidate/proposal required')
 start=0 if arm=='left' else 7;side=0 if arm=='left' else 1
 delta=p[:,start:start+6]-c[:,start:start+6]
 peak=float(np.max(np.abs(delta)));slew=float(np.max(np.abs(np.diff(np.vstack([np.zeros((1,6)),delta,np.zeros((1,6))]),axis=0))))
 # Execution may replace any remaining guided suffix by native C0 immediately.
 # Bounding only adjacent planned corrections cannot bound that new transition.
 # Keep every correction within the slew cap so *any* cutover to zero is valid.
 scale=min(1.,.05/max(peak,1e-12),.01/max(slew,1e-12),.01/max(peak,1e-12));before=paths(c)[:,side]
 attempts=[]
 for k in range(9):
  factor=scale*(.5**k);selected=c.copy();selected[:,start:start+6]=c[:,start:start+6]+factor*delta
  shift=float(np.max(np.linalg.norm(paths(selected)[:,side]-before,axis=-1)))
  attempts.append({'scale':factor,'max_nominal_tcp_edit_m':shift})
  if shift<=.01:
   return selected,{'requested_joint_edit_rad':peak,'requested_joint_correction_slew_rad':slew,
    'effective_scale':factor,'backtracking':attempts,'joint_cap_rad':.05,'joint_correction_slew_cap_rad':.01,
    'any_native_cutover_correction_cap_rad':.01,'tcp_cap_m':.01}
 return c.copy(),{'effective_scale':0.,'backtracking':attempts,'reason':'no_bounded_direction'}
