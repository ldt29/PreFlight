"""Explicit black/no-depth failures; public camera data only, never scene identity."""
import numpy as np
from pi05_rgbd_packet import VIEWS


def validate(frames):
 rows=[]
 for name in VIEWS:
  rgb=np.asarray(frames[name]['rgb']);depth=np.asarray(frames[name]['depth_m'])
  if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[-1]!=3 or depth.shape!=rgb.shape[:2] or depth.dtype.kind!='f':raise ValueError('invalid native RGB-D format: '+name)
  valid=np.isfinite(depth)&(depth>0)
  if not np.any(rgb):raise ValueError('all-black public camera frame: '+name)
  if not valid.any():raise ValueError('no valid native optical depth: '+name)
  rows.append({'view':name,'nonzero_rgb_values':int(np.count_nonzero(rgb)),'valid_depth_pixels':int(valid.sum()),'pixels':int(depth.size)})
 return rows


def audit_AA(parent):
 import hashlib,json
 from pathlib import Path
 protocol=json.loads((parent/'protocol.json').read_text());rows=[]
 for label,ref in protocol['children'].items():
  wave=Path(ref['wave'])
  for layout in range(16,26):
   events=wave/'jobs'/str(layout)/'baseline/runtime_baseline/events.jsonl'
   packets=[json.loads(s) for s in events.read_text().splitlines() if s.strip()]
   for packet in (e for e in packets if e.get('event')=='rgbd_sensor_packet'):
    p=Path(packet['archive_path']);raw=p.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=packet['metadata']['archive_sha256']:raise ValueError('AA raw sensor archive changed')
    with np.load(p,allow_pickle=False) as z:frames={name:{k:z[name+'__'+k] for k in ('rgb','depth_m')} for name in VIEWS}
    rows.append({'child':label,'layout':layout,'chunk':packet['chunk'],'archive_sha256':packet['metadata']['archive_sha256'],'views':validate(frames)})
 return {'passed':bool(rows),'packets':len(rows),'rows':rows,'scope':'Supplemental v1.4 black/no-depth validity predicate on unchanged native020 camera arrays; no renderer/client/output modification or agent performance.'}
