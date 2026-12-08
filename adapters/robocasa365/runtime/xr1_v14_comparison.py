"""Blinded public comparison packets and conservative guided/native selection.

No simulator object, task scorer, oracle, reward or success is accepted here.
"""
import hashlib
import json
import math
import random
import numpy as np
from PIL import Image, ImageDraw
from xr1_g1_point_tool import action_ref

REASONS = {'better_approach_alignment', 'wrong_object_or_part', 'observable_obstruction',
           'wrong_phase', 'all_equivalent', 'insufficient_visual_evidence'}


def nominal(action, start):
    a, start = np.asarray(action, dtype=np.float32), np.asarray(start, dtype=float)
    action_ref(a)
    if start.shape != (3,) or not np.isfinite(start).all():
        raise ValueError('comparison public EE')
    return start + np.cumsum(np.clip(a[:, :3], -1, 1) * (.05*.22019056029085984), axis=0)


def packet(sensor, candidates, observation_id, label_seed):
    if not observation_id or len(candidates) != 4 or len({c['seed'] for c in candidates}) != 4:
        raise ValueError('comparison binding')
    order = list(range(4)); random.Random(int(label_seed)).shuffle(order)
    mapping = {label: candidates[i] for label, i in zip('ABCD', order)}
    views = []
    for camera in sensor.cameras:
        if camera['name'] not in ('left', 'right', 'wrist'):
            raise ValueError('comparison camera')
        world_from_camera = np.asarray(camera['world_from_camera'], float)
        camera_from_world = np.linalg.inv(world_from_camera)
        intrinsics = np.asarray(camera['intrinsics'], float)
        tiles, paths = [], {}
        for label, candidate in mapping.items():
            if action_ref(candidate['action']) != candidate['candidate_ref']:
                raise ValueError('comparison candidate digest')
            path = nominal(candidate['action'], sensor.ee_base)
            world = path @ sensor.world_from_base[:3, :3].T + sensor.world_from_base[:3, 3]
            xyz = world @ camera_from_world[:3, :3].T + camera_from_world[:3, 3]
            image = Image.fromarray(camera['rgb'].copy()); draw = ImageDraw.Draw(image)
            previous = None; marks = []
            for i, point in enumerate(xyz):
                uv = intrinsics @ point
                visible = point[2] > .02
                if visible:
                    uv = uv[:2] / uv[2]
                    visible = np.isfinite(uv).all() and (uv >= 0).all() and (uv < 256).all()
                if visible:
                    xy = tuple(map(float, uv))
                    if previous is not None:draw.line((*previous, *xy), fill='red', width=2)
                    if i in (3, 7, 11, 15):
                        x, y = xy; draw.ellipse((x-2,y-2,x+2,y+2), fill='red', outline='white')
                        marks.append({'step': i+1, 'pixel': list(xy)})
                    previous = xy
                else:previous = None
            draw.rectangle((0,0,255,25), fill='black')
            draw.text((4,4), label+' nominal path'+(' (offscreen)' if not marks else ''), fill='white')
            tiles.append(image); paths[label] = marks
        mosaic = Image.new('RGB', (512,512))
        for i, tile in enumerate(tiles):mosaic.paste(tile, ((i%2)*256,(i//2)*256))
        depth = camera['depth_m']
        # Every available native depth pixel is delivered in a separate image,
        # not merely saved on disk. Metric scale and invalid values explicit.
        depth_image = None
        if depth is not None:
            z = np.asarray(depth, float); valid = np.isfinite(z) & (z > 0)
            display = np.zeros((256,256,3), np.uint8)
            display[valid] = (1 + 254*np.minimum(z[valid]/3., 1.)).astype(np.uint8)[:,None]
            depth_image = display
        views.append({'name': camera['name'], 'rgb_overlays': np.asarray(mosaic),
                      'depth_image': depth_image, 'depth_encoding': 'black invalid; gray1..255 linear0..3m saturated3m',
                      'path_marks': paths, 'calibration_ref': camera['calibration_ref']})
    if {v['name'] for v in views} != {'left','right','wrist'}:
        raise ValueError('comparison requires every policy camera')
    binding = {'observation_id': observation_id, 'robot_ref': sensor.robot_ref,
               'labels': {k: {'candidate_ref': v['candidate_ref'], 'seed': v['seed']} for k,v in mapping.items()},
               'source_hashes': sensor.source_hashes}
    ref = hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest()
    return {'packet_ref': ref, 'binding': binding, 'views': views}, mapping


def ranking(answer, packet_ref):
    if answer.get('packet_ref') != packet_ref or answer.get('reason_category') not in REASONS:
        raise ValueError('ranking provenance/reason')
    reason = answer.get('observable_reason')
    if not isinstance(reason,str) or not 5 <= len(reason) <= 1200:
        raise ValueError('ranking observable evidence')
    if answer.get('all_equivalent') is True:
        if answer.get('ranking') not in ([], None):raise ValueError('equivalent ranking contradiction')
        return None
    order = answer.get('ranking')
    if not isinstance(order,list) or len(order)!=4 or set(order)!=set('ABCD'):
        raise ValueError('ranking must permute all labels')
    confidence = float(answer.get('confidence',0))
    if not math.isfinite(confidence) or not .6 < confidence <= 1:
        raise ValueError('ranking confidence')
    return order


def target(answer, packet, mapping, sensor):
    order = ranking(answer, packet['packet_ref'])
    if order is None:return None
    # The objective is a mean of decoded top candidates, not direct execution
    # of an averaged high dimensional action with unreviewed gripper changes.
    return ((2*nominal(mapping[order[0]]['action'],sensor.ee_base)+
             nominal(mapping[order[1]]['action'],sensor.ee_base))/3).tolist()


def verify(answer, *, observation_id, native, guided):
    """Fail closed; never treat target distance as independent confirmation."""
    native_ref, guided_ref = action_ref(native), action_ref(guided)
    if not isinstance(answer,dict):return False,'verifier_failure'
    checks = (answer.get('observation_id') == observation_id,
              answer.get('native_ref') == native_ref, answer.get('guided_ref') == guided_ref,
              answer.get('choice') == 'guided', answer.get('reason_category') in REASONS - {'all_equivalent','insufficient_visual_evidence'},
              isinstance(answer.get('observable_reason'),str) and 5 <= len(answer['observable_reason']) <= 1200)
    return (True,'visual_verifier_approved') if all(checks) else (False,'native_verifier_fallback')


class StageHysteresis:
    """Debounce observable phase proposals; never unlock contact/native latch."""
    def __init__(self):self.phase='approach'; self.pending=None; self.count=0; self.latched=False
    def update(self, phase, confidence, evidence, *, contact_or_holding=False):
        if contact_or_holding:self.latched=True
        if self.latched:return 'native_after_contact'
        if phase not in ('approach','contact','transport','place','unknown') or not isinstance(evidence,str) or not evidence:
            raise ValueError('phase evidence')
        confidence=float(confidence)
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:raise ValueError('phase confidence')
        if phase==self.phase or confidence<.6:self.pending=None;self.count=0;return self.phase
        if confidence<.8:return self.phase
        if phase==self.pending:self.count+=1
        else:self.pending=phase;self.count=1
        if self.count>=2:
            self.phase=phase;self.pending=None;self.count=0
            if phase in ('contact','transport','place'):self.latched=True
        return 'native_after_contact' if self.latched else self.phase
