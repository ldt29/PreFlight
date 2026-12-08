"""Public geometric verification, adapted VERITAS endpoint-progress organization.

VERITAS88962258bf1dd961b894b87ed0527d9bb4197cb8 score_trace/finite selector
(MIT, licenses/VERITAS_MIT.txt). Independently implemented for native 3D RGB-D:
adds source-surface reprojection/depth corroboration and measured-start approach.
No simulator objects, reward, success, inferred grasp or trained critic. This
cannot establish semantic identity, contact, object motion or full collision
clearance. Existing model/grounder identity and execution checks remain required.
"""
import io
import numpy as np
from PIL import Image,ImageDraw,ImageOps
from pi05_rgbd_packet import VIEWS,_project,array_ref
from pi05_depth_geometry import depth_target


def surface_support(frames,point):
 rows=[]
 for name in VIEWS:
  f=frames[name];world_to_optical=np.linalg.inv(f['world_from_optical']);q=world_to_optical@np.r_[point,1.]
  pixel=None;error=None;reason='behind_camera';supported=False
  if q[2]>0:
   uv=f['intrinsic']@q[:3];pixel=(uv[:2]/uv[2]).tolist()
   try:
    measured=depth_target(f['depth_m'],pixel,f['intrinsic'],world_to_optical)
    error=float(np.linalg.norm(np.asarray(measured['world_xyz'])-point));supported=error<=.01
    reason='depth_corroborated' if supported else 'occluded_or_depth_disagrees'
   except (ValueError,IndexError,np.linalg.LinAlgError):reason='range_unavailable_or_discontinuous'
  rows.append({'view':name,'pixel_xy':pixel,'world_surface_discrepancy_m':error,'supported':supported,'reason':reason})
 return rows


def relation(current,candidate,guided,point,*,arm):
 current=np.asarray(current,float);c=np.asarray(candidate,float);g=np.asarray(guided,float);p=np.asarray(point,float)
 if current.shape!=(2,3) or c.shape!=g.shape or c.ndim!=3 or c.shape[1:]!=(2,3) or p.shape!=(3,) or arm not in ('left','right') or not all(np.isfinite(x).all() for x in (current,c,g,p)):
  raise ValueError('finite bound public TCP paths/target required')
 side=0 if arm=='left' else 1
 start=float(np.linalg.norm(current[side]-p));before=float(np.linalg.norm(c[-1,side]-p));after=float(np.linalg.norm(g[-1,side]-p))
 # Measured-start progress rejects withdrawal even if G improves slightly over
 # a withdrawing C0. Multi-view surface support is a separate required test.
 result={'measured_start_distance_m':start,'C0_endpoint_distance_m':before,'G_endpoint_distance_m':after,
  'G_measured_start_progress_m':start-after,'G_vs_C0_endpoint_improvement_m':before-after,
  'remaining_stand_off_m':after,'approach_progress_threshold_m':.001,'comparison_threshold_m':.0001}
 result['qualified']=bool(start-after>=.001 and before-after>=.0001 and after>.027)
 return result


def overlays(frames,candidate,guided,point=None):
 image=Image.new('RGB',(960,536),'black');draw=ImageDraw.Draw(image)
 for row,(label,path) in enumerate((('C0 original',candidate),('G final bounded',guided))):
  for col,name in enumerate(VIEWS):
   tile=Image.fromarray(frames[name]['rgb']).copy();od=ImageDraw.Draw(tile);uv,valid=_project(path,frames[name])
   for side,color in enumerate(('yellow','cyan')):
    for i in range(1,len(uv)):
     if valid[i-1:i+1,side].all() and np.max(np.abs(uv[i-1:i+1,side]))<1e6:od.line([tuple(p) for p in uv[i-1:i+1,side]],fill=color,width=3)
   if point is not None:
    q=np.linalg.inv(frames[name]['world_from_optical'])@np.r_[point,1.]
    if q[2]>0:
     uvp=frames[name]['intrinsic']@q[:3];x,y=uvp[:2]/uvp[2]
     if np.isfinite([x,y]).all() and max(abs(x),abs(y))<1e6:
      od.line((x-6,y,x+6,y),fill='magenta',width=2);od.line((x,y-6,x,y+6),fill='magenta',width=2)
   fitted=ImageOps.contain(tile,(320,240),Image.Resampling.NEAREST);image.paste(fitted,(col*320,row*268+28));draw.text((col*320+4,row*268+5),label+' '+name,fill='white')
 stream=io.BytesIO();image.save(stream,format='PNG');return stream.getvalue()


def verify(model,candidate,guided,cal,decision,report):
 frames,refs,_,_=model._current_rgbd();arm=decision['arm']
 c=model._native_tcp_paths(candidate,cal);g=model._native_tcp_paths(guided,cal)
 # The condition is a publicly depth-lifted hypothesis in normal operation;
 # the isolated oracle diagnostic explicitly substitutes only this condition.
 point=np.asarray(report['condition_world_m'],float)
 state=np.asarray(report['public_state'])
 current=model._native_tcp_paths(state[None,:],cal)[0]
 geometry=relation(current,c,g,point,arm=arm)
 relative_mode=report.get('stalled_native_candidate') is True
 if relative_mode:
  from pi05_relative_feasibility_dev import relation as relative_relation
  relative=relative_relation(c,g,point,arm=arm)
  geometry['stalled_relative']=relative
  geometry['qualified']=relative['qualified']
 support=surface_support(frames,point)
 surface_ok=support[0]['supported'] and sum(x['supported'] for x in support)>=2
 approved=bool(geometry['qualified'] and surface_ok and decision.get('phase')=='approach' and
  not model.grasp_gate.confirmed and np.min(state[[6,13]])>=.9)
 path=model.out/('v14_verification_%04d.png'%model.chunk);png=overlays(frames,c,g,point)
 path.open('xb').write(png)
 import hashlib
 archive=model.out/('v14_verification_%04d.npz'%model.chunk)
 with archive.open('xb') as stream:
  np.savez_compressed(stream,C0_commands=candidate,G_commands=guided,C0_tcp_world_m=c,G_tcp_world_m=g,
   current_tcp_world_m=current,condition_world_m=point,public_state=state)
 return {'source_observation_ref':refs['observation_ref'],'C0_ref':array_ref(candidate),'guided_ref':array_ref(guided),
  'verifier_version':'Dojo_v1.4_VERITAS_style_public_RGBD_geometry_001','verdict':'guided_better' if approved else 'native_preferred',
  'approved':approved,'observable_reason':('G improves target error >=1mm at every executed-prefix step relative to C0; current surface is corroborated by head and wrist.' if relative_mode else 'G makes >=1mm measured-start approach and >=.1mm improvement over C0; selected surface hypothesis is spatially corroborated by head plus >=1wrist depth.') if approved else 'Public measured-start approach, native improvement, open-gripper phase or independent multi-view surface support failed.',
  'checked_prefix':len(guided),'check_results':{'geometry':geometry,'surface_support':support,'common_native_checks':report['native_gate']},
  'deterministic_inputs':{'condition_world_m':point.tolist(),'state_ref':array_ref(state),'RGBD_refs':refs},
  'overlay_ref':{'path':str(path),'sha256':hashlib.sha256(png).hexdigest()},'model_calls':0,'archive_ref':{'path':str(archive),'sha256':hashlib.sha256(archive.read_bytes()).hexdigest()},
  'scope':'Public functional-geometry verification only. No semantic identity/contact/grasp/object motion/full collision guarantee; common model identity and per-command stand-off remain authoritative. No candidate-dependent data reaches observation-only model.'}
