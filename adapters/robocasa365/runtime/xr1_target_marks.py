"""v1.5 public RGB-only proposals and WHICH-only reviewer boundary.

No detector labels, simulator IDs, task-specific regions or evaluator references.
SAM automatic grid proposals are reacquired at every review. Geometry never
accepts model-generated coordinates. See official transformers mask-generation.
"""
import hashlib
import json
import numpy as np
from PIL import Image, ImageDraw
from xr1_general_sensors import array_sha

FIELDS = ('observation_ref', 'mode', 'phase', 'object', 'part', 'marks',
          'identity_status', 'confidence', 'observable_reason', 'veto_category')
VETO = ('none', 'occluded', 'ambiguous_identity', 'no_matching_mark',
        'contact_or_holding', 'phase_uncertain', 'equivalent', 'unsafe_visible')


class SamProposals:
    def __init__(self, model='facebook/sam-vit-base', device='cpu'):
        from transformers import pipeline
        self.model = model
        self.generator = pipeline('mask-generation', model=model, device=device)

    def __call__(self, rgb):
        raw = np.asarray(rgb)
        if raw.shape != (256, 256, 3) or raw.dtype != np.uint8:
            raise ValueError('native RGB required')
        output = self.generator(Image.fromarray(raw), points_per_batch=64,
                                points_per_crop=32, crops_n_layers=0,
                                pred_iou_thresh=.88, stability_score_thresh=.95)
        return proposals(raw, output['masks'], output['scores'])


def proposals(rgb, masks, scores, limit=48):
    """Score-ranked RGB-only masks; stable tie breaking, no target-conditioned ROI."""
    candidates = []
    for mask, score in zip(masks, scores):
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (256, 256):
            raise ValueError('mask shape')
        ys, xs = np.nonzero(mask)
        if len(xs) < 25 or len(xs) > 32768 or not np.isfinite(float(score)):
            continue
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        if min(bbox[2]-bbox[0], bbox[3]-bbox[1]) < 4:
            continue
        candidates.append(dict(mask=mask, score=float(score), bbox=bbox,
                               mask_sha=array_sha(mask), rgb_sha=array_sha(rgb)))
    candidates.sort(key=lambda p: (-p['score'], p['mask_sha']))
    kept = []
    for p in candidates:
        if any(np.logical_and(p['mask'], q['mask']).sum() /
               np.logical_or(p['mask'], q['mask']).sum() > .95 for q in kept):
            continue
        kept.append(p)
        if len(kept) == limit:
            break
    for i, p in enumerate(kept):
        p['mark'] = i+1
    return kept


def mark_images(sensor, by_camera):
    """All views, originals plus numbered mask pages; no candidate geometry."""
    result = []
    for c in sensor.cameras:
        name = c['name']; raw = c['rgb']; items = by_camera[name]
        result.append((name+'_original_RGB', raw))
        for start in range(0, max(1, len(items)), 16):
            im = Image.fromarray(raw.copy()).convert('RGBA')
            layer = np.zeros((256, 256, 4), np.uint8)
            for p in items[start:start+16]:
                i = p['mark']; color = ((53*i)%200+40, (97*i)%200+40, (149*i)%200+40)
                layer[p['mask']] = (*color, 65)
            im = Image.alpha_composite(im, Image.fromarray(layer)).convert('RGB')
            draw = ImageDraw.Draw(im)
            for p in items[start:start+16]:
                y, x = np.argwhere(p['mask']).mean(axis=0)
                # Label location is display-only; deterministic geometry uses mask.
                draw.rectangle((x-1, y-1, x+18, y+12), fill='black')
                draw.text((x, y), str(p['mark']), fill='white')
            result.append((name+f'_numbered_masks_{start//16}', np.asarray(im)))
        d = c['depth_m']; display = np.zeros((256, 256, 3), np.uint8)
        if d is not None:
            valid = np.isfinite(d) & (d > 0)
            display[valid] = (1+np.minimum(d[valid], 3)/3*254).astype(np.uint8)[:, None]
        result.append((name+'_native_metric_depth', display))
    return result


def choice_prompt(instruction, observation_ref, by_camera):
    inventory = {c: [p['mark'] for p in items] for c, items in by_camera.items()}
    return ('RoboCasa MemGuide v1.5 WHICH-only review. Task: '+instruction+
            '\nSelect the target object or part needed at the CURRENT first noncontact approach stage. '
            'Select one part mark in the clearest current view. The host checks calibrated depth consistency across all other views. '
            'Choose only numbered segmentation marks from the shown mask pages; '
            'marks are local to their camera. For noncontact approach, an object/body-surface mask is a valid target: name that coarse surface honestly and do not claim a grasp/contact keypoint. '
            'Prefer an isolated functional part when clearly available. A whole-object or lid mask must never be labelled handle/rim/control. If no matching object or part mask is visible, veto no_matching_mark. '
            'Never return coordinates, offsets, distances, directions or a motion ranking. '
            'Depth is benchmark native RGB-D; black invalid, gray linear0..3m. '
            'Phase approach/contact/grasp/transport/place/observe/unknown. '
            'Mode select or veto. marks is a list of {camera:left/right/wrist,mark:integer}, '
            'at most one per camera; empty on veto. identity_status '
            'consistent/uncertain/contradicted. confidence is an uncalibrated0..1 score. '
            'observable_reason must describe visible identity/phase evidence. '
            'veto_category one of '+json.dumps(VETO)+'. observation_ref='+observation_ref+
            '. Available marks='+json.dumps(inventory)+'. Return exactly '+json.dumps(FIELDS)+'.')


def parse_choice(answer, observation_ref, by_camera):
    if not isinstance(answer, dict) or set(answer) != set(FIELDS):
        raise ValueError('WHICH-only response fields; coordinates forbidden')
    if answer['observation_ref'] != observation_ref:
        raise ValueError('mark observation provenance')
    if answer['mode'] not in ('select', 'veto') or answer['phase'] not in (
            'approach', 'contact', 'grasp', 'transport', 'place', 'observe', 'unknown'):
        raise ValueError('mark mode/phase')
    if answer['identity_status'] not in ('consistent', 'uncertain', 'contradicted'):
        raise ValueError('mark identity')
    conf = answer['confidence']
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not np.isfinite(conf) or not 0 <= conf <= 1:
        raise ValueError('mark confidence')
    for key in ('object', 'part', 'observable_reason'):
        if not isinstance(answer[key], str) or not 1 <= len(answer[key]) <= 1200:
            raise ValueError('mark observable evidence')
    if answer['veto_category'] not in VETO or not isinstance(answer['marks'], list):
        raise ValueError('mark veto')
    seen = set()
    for item in answer['marks']:
        if not isinstance(item, dict) or set(item) != {'camera', 'mark'}:
            raise ValueError('mark fields')
        c, m = item['camera'], item['mark']
        if c in seen or c not in by_camera or type(m) is not int or m not in [p['mark'] for p in by_camera[c]]:
            raise ValueError('mark inventory binding')
        seen.add(c)
    if answer['mode'] == 'veto':
        if answer['marks'] or answer['veto_category'] == 'none':
            raise ValueError('veto must be explicit')
    elif len(seen) < 1 or answer['veto_category'] != 'none':
        raise ValueError('selection needs a current view and no veto')
    return answer


def packet_ref(sensor, by_camera):
    binding = {'sources': sensor.source_hashes,
               'masks': {c: [(p['mark'], p['mask_sha']) for p in items]
                         for c, items in by_camera.items()}}
    return hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
