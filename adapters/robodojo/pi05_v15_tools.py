"""Public, review-bound inspection tools. No policy/planner or action interface.

Original dispatcher implementing the coordinator's tool_use_v1 contract. Initial
SAM catalogue reuse is explicit, not an unobserved fresh detector invocation.
Only preview copies of the qualified CurrentFilter may be changed here.
"""
import copy
import hashlib
import io
import json
import time
from pathlib import Path

import jsonschema
import numpy as np
from PIL import Image, ImageDraw

from pi05_v15_marks import CurrentFilter, VIEWS, project_point
from pi05_rgbd_packet import array_ref
from pi05_v15_host import bind_arm

SCHEMA = json.loads(Path(__file__).with_name('pi05_tool_api_v1.schema.json').read_text())
LIMITS = json.loads(Path(__file__).with_name('pi05_tool_api_v1_limits.json').read_text())
VALIDATOR = jsonschema.Draft202012Validator(SCHEMA)
POINT_RULE = 'native_v15_mask_centroid_interior_v1'
PRESET = 'native_v15_SAM2automatic_v1'
PERCEPTION = {'segment', 'ground', 'measure', 'project', 'track', 'check', 'local_points'}


def validate_message(message):
    errors = sorted(VALIDATOR.iter_errors(message), key=lambda e: str(e.path))
    if errors:
        raise ValueError('tool_use_v1 schema: ' + errors[0].message[:250])
    return copy.deepcopy(message)


class SourceError(ValueError):
    pass


class ReviewTools:
    """An immutable public capture plus local result registry and hypothesis notes.

    `memory` must already be a public, control-sanitized record map. Further topic
    masking is performed here before lookup, so hidden data cannot leak as counts.
    No arbitrary model path, callback or private evaluator inputs are accepted.
    """
    def __init__(self, *, review_ref, frames, proposal, frame_ref, filter_state=None,
                 candidate_visible=True, feedback_visible=True, paths=None,
                 state=None, current_tcp=None, memory=None, clock=time.monotonic,
                 charge=None, inspection_slots=None):
        self.review_ref = review_ref
        self.frames = copy.deepcopy(frames)
        self.sensor_refs = {v: {k: array_ref(value) for k, value in frame.items()}
                            for v, frame in self.frames.items()}
        self.proposal = copy.deepcopy(proposal)
        self.frame_ref = frame_ref
        self.filter = copy.deepcopy(filter_state or CurrentFilter())
        self.candidate_visible = candidate_visible
        self.feedback_visible = feedback_visible
        # Candidate-blind mode deliberately does not copy/read candidate arrays.
        self.paths = copy.deepcopy(paths) if candidate_visible else None
        self.state = copy.deepcopy(state) if candidate_visible else None
        self.current_tcp = copy.deepcopy(current_tcp) if candidate_visible else None
        source_memory = memory or {}
        self.memory = copy.deepcopy(source_memory if feedback_visible else
                                    {'recent_observations': source_memory.get('recent_observations', [])})
        self.clock = clock
        self.charge = charge
        self.inspection_slots = inspection_slots
        self.started = clock()
        self.calls = []
        self.results = {}
        self.points = {}
        self.notes = []
        self.closed = False
        self.view_refs = {v: review_ref + ':view:' + v for v in VIEWS}
        self.mark_refs = {review_ref + ':mark:' + m['mark_id']: m for m in self.proposal['marks']}
        self.track_ref = review_ref + ':committed_track'

    def catalogue(self):
        return {'api_version': 'tool_use_v1', 'review_ref': self.review_ref,
                'proposal_set_ref': self.proposal['proposal_set_ref'],
                'view_refs': self.view_refs, 'point_rule_ref': POINT_RULE,
                'sensor_array_refs': self.sensor_refs,
                'preset_ref': PRESET, 'mark_refs': list(self.mark_refs),
                'track_ref': self.track_ref if self.feedback_visible and self.filter.last else None,
                'capabilities': {'ground': 'unsupported: public query wrapper not qualified in this profile',
                    'segment': 'automatic current-source SAM catalogue cache; no new backend inference',
                    'crop_zoom': 'current mask extent and full source-view context',
                    'local_points': 'GPU current-parent local edge-point hypotheses with individual current depth measurements; semantic identity and part must be visually verified',
                    'measure': 'qualified v1.5 current-depth geometry preview',
                    'project': 'native calibrated projection, not instance identification',
                    'track': 'current-measurement/filter association hypothesis, not optical flow',
                    'check': 'public geometry/native C0 approach only; planner/IK/collision preview unsupported',
                    'memory_read': 'public/control-scoped observations and hypotheses',
                    'memory_note': 'hypothesis only; cannot alter truth, trust or filter'}}

    def _mark(self, ref):
        if ref not in self.mark_refs:
            raise SourceError('unknown or noncurrent mark reference')
        return self.mark_refs[ref]

    def _views(self, refs):
        reverse = {r: v for v, r in self.view_refs.items()}
        if any(r not in reverse for r in refs):
            raise SourceError('unknown or noncurrent view reference')
        return [reverse[r] for r in refs]

    def _geometry(self, mark, *, tracking=False):
        # Querying competing targets never commits filter state. A plain measure
        # does not assert semantic continuity; track explicitly previews it.
        preview = copy.deepcopy(self.filter)
        identity = preview.last['identity'] if tracking and preview.last else 'unconfirmed:' + mark['mark_id']
        return preview.update(self.frames, mark, semantic_identity=identity,
            frame_ref=self.frame_ref, observation_ref=self.proposal['observation_ref'])

    def _image(self, image):
        image = image.copy()
        image.thumbnail((512, 512), Image.Resampling.NEAREST)
        stream = io.BytesIO()
        image.save(stream, format='PNG')
        return stream.getvalue()

    def _run(self, name, args, result_ref):
        if name == 'ground':
            self._views(args['view_refs'])
            return 'unsupported', {'reason': 'No qualified read-only query ground wrapper in this profile'}, []
        if name == 'segment':
            views = self._views(args['view_refs'])
            if args['preset_ref'] != PRESET:
                raise SourceError('unknown segmentation preset')
            if args['mode'] != 'automatic':
                return 'unsupported', {'reason': 'This SAM endpoint exposes automatic masks only'}, []
            marks = [{k: m[k] for k in ('mark_id', 'view', 'support_kind', 'mask_sha256')}
                     for m in self.proposal['marks'] if m['view'] in views]
            return ('ok' if marks else 'empty'), {'cache_hit': True,
                'cache_key': self.proposal['proposal_set_ref'], 'gpu_backend_view_inferences': 0,
                'marks': marks, 'proposal_set_ref': self.proposal['proposal_set_ref']}, []
        if name == 'local_points':
            from pi05_local_point_candidates_dev import propose
            from pi05_local_point_binding_dev import bind
            from pi05_v15_marks import current_support
            parent = self._mark(args['region_ref'])
            if parent['support_kind'] != 'object_silhouette':
                raise SourceError('local points require a current whole-object parent hypothesis')
            candidates, metadata = propose(self.frames[parent['view']], parent['mask'])
            eligible = []
            for point in candidates:
                try:
                    current_support(self.frames, {'view': parent['view'], 'mask': point['mask']}, np.asarray(point['raw_world_m']))
                    eligible.append(point)
                except ValueError:
                    continue
            if not eligible:
                return 'empty', {'reason': 'no current multi-view supported local points'}, []
            revised, added = bind(self.proposal, self.frames, parent['mark_id'], eligible)
            measured = []
            for mark in added:
                try:
                    _, geometry = self._geometry(mark)
                    measured.append({'mark_ref': self.review_ref+':mark:'+mark['mark_id'], 'geometry': geometry})
                except ValueError:
                    continue
            image = Image.fromarray(self.frames[parent['view']]['rgb']).copy()
            draw = ImageDraw.Draw(image)
            for mark in added:
                x, y = mark['pixel_xy']
                draw.ellipse((x-5, y-5, x+5, y+5), outline='magenta', width=2)
                draw.text((x+5, y-10), mark['mark_id'], fill='yellow', stroke_width=1, stroke_fill='black')
            self._pending_local = revised
            return 'ok', {'parent_ref': args['region_ref'], 'proposal_set_ref': revised['proposal_set_ref'],
                'mark_refs': [self.review_ref+':mark:'+m['mark_id'] for m in added],
                'measured_marks': measured,
                'generated': len(candidates), 'supported': len(added),
                'scope': 'Each listed measured mark has an independent current depth preview; visually verify part and identity. Host remeasures before any action.'}, [self._image(image)]
        if name == 'crop_zoom':
            mark = self._mark(args['region_ref'])
            frame = self.frames[mark['view']]
            ys, xs = np.nonzero(mark['mask'])
            if not len(xs):
                return 'empty', {'reason': 'empty current mask'}, []
            height, width = frame['rgb'].shape[:2]
            padding = max(4, int(max(xs.max()-xs.min()+1, ys.max()-ys.min()+1) / args['zoom']))
            box = [max(0, int(xs.min())-padding), max(0, int(ys.min())-padding),
                   min(width, int(xs.max())+padding+1), min(height, int(ys.max())+padding+1)]
            full = Image.fromarray(frame['rgb'])
            draw = ImageDraw.Draw(full)
            draw.rectangle(box, outline='magenta', width=2)
            draw.text((box[0], max(0, box[1]-12)), 'mark ' + mark['mark_id'], fill='magenta')
            crop = Image.fromarray(frame['rgb']).crop(box)
            scale = min(512/crop.width, 512/crop.height)
            crop = crop.resize((max(1, int(crop.width*scale)), max(1, int(crop.height*scale))), Image.Resampling.NEAREST)
            return ('ok', {'view_ref': self.view_refs[mark['view']], 'mark_ref': args['region_ref'],
                'crop_original_xyxy': box, 'original_size_wh': [width, height],
                'crop_returned_size_wh': list(crop.size),
                'original_from_crop': [[(box[2]-box[0])/crop.width, 0, box[0]],
                    [0, (box[3]-box[1])/crop.height, box[1]], [0, 0, 1]],
                'scope': 'Enlargement creates no new sensor detail; second image is full labelled context'},
                [self._image(crop), self._image(full)])
        if name in ('measure', 'track', 'check'):
            ref = args.get('mark_ref', args.get('current_mark_ref'))
            mark = self._mark(ref)
            if name == 'measure' and args['point_rule_ref'] != POINT_RULE:
                raise SourceError('unknown registered point rule')
            if name == 'track':
                if not self.feedback_visible:
                    return 'withheld', {'reason': 'Track memory withheld by control'}, []
                if args['track_ref'] != self.track_ref:
                    raise SourceError('unknown committed track')
                if self.filter.last is None:
                    return 'empty', {'reason': 'no committed public track'}, []
            if name == 'check' and args['scope'] == 'native_approach' and not self.candidate_visible:
                return 'withheld', {'reason': 'Candidate-dependent checks withheld by control'}, []
            try:
                point, record = self._geometry(mark, tracking=name == 'track')
            except ValueError as exc:
                return 'empty', {'valid': False, 'reason': str(exc), 'mark_ref': ref}, []
            point_ref = result_ref + ':point'
            self.points[point_ref] = point.copy()
            payload = {'valid': True, 'mark_ref': ref, 'point_ref': point_ref,
                'frame_ref': self.frame_ref, 'units': 'metres', 'geometry': record,
                'depth_source_ref': self.view_refs[mark['view']],
                'scope': 'Pure preview; support does not establish semantic/contact identity; final host must recheck'}
            if name == 'check' and args['scope'] == 'native_approach':
                if self.paths is None or self.state is None or self.current_tcp is None:
                    return 'unsupported', {'reason': 'native read-only C0 binding unavailable'}, []
                arm, binding = bind_arm(self.state, self.current_tcp, self.paths, point)
                payload.update(native_arm=arm, native_binding=binding,
                    IK_collision_preview='unsupported; downstream checked AGP unchanged')
            return 'ok', payload, []
        if name == 'project':
            if args['point_ref'] not in self.points:
                raise SourceError('unknown/noncurrent preview point')
            point = self.points[args['point_ref']]
            rows = []
            images = []
            for view in self._views(args['view_refs']):
                frame = self.frames[view]
                image = Image.fromarray(frame['rgb'])
                row = {'view_ref': self.view_refs[view], 'instance_association': 'unknown'}
                try:
                    uv = project_point(frame, point)
                    x, y = np.rint(uv).astype(int)
                    height, width = frame['depth_m'].shape
                    row['pixel_xy_host'] = uv.tolist()
                    if not (0 <= x < width and 0 <= y < height):
                        row['status'] = 'offscreen'
                    else:
                        camera = np.linalg.solve(frame['world_from_optical'], np.r_[point, 1])
                        z = float(frame['depth_m'][y, x])
                        residual = float(camera[2]-z)
                        row.update(depth_m=z if np.isfinite(z) else None,
                            signed_residual_m=residual if np.isfinite(residual) else None,
                            status='unknown_invalid_depth' if not np.isfinite(z) or z <= 0 else
                            'depth_agreement' if abs(residual) <= .01 else
                            'occluded_or_contradicted' if residual > .01 else 'depth_contradiction')
                        ImageDraw.Draw(image).ellipse((x-5, y-5, x+5, y+5), outline='magenta', width=2)
                except ValueError:
                    row['status'] = 'behind_camera'
                rows.append(row)
                images.append(self._image(image))
            return 'ok', {'point_ref': args['point_ref'], 'views': rows,
                'scope': 'Depth agreement is not same-instance confirmation'}, images
        if name == 'memory_read':
            topic = args['topic']
            if not self.feedback_visible and topic != 'recent_observations':
                return 'withheld', {'reason': 'Control masks target/intervention/hypothesis memory before retrieval'}, []
            rows = self.notes if topic == 'hypotheses' else self.memory.get(topic, [])
            return 'ok', {'topic': topic, 'records': copy.deepcopy(rows[-args['limit']:])}, []
        if name == 'memory_note':
            if self.notes:
                return 'budget_exhausted', {'reason': 'one hypothesis note per review'}, []
            if any(r not in self.results and r != self.proposal['proposal_set_ref'] for r in args['evidence_refs']):
                raise SourceError('unknown hypothesis evidence reference')
            self.notes.append({'kind': 'model_hypothesis', 'text': args['text'],
                'evidence_refs': copy.deepcopy(args['evidence_refs']), 'review_ref': self.review_ref,
                'scope': 'Not an observed outcome, grasp, identity, execution or trust update'})
            return 'ok', {'note': copy.deepcopy(self.notes[-1])}, []
        raise ValueError('unknown tool')

    def dispatch(self, message):
        message = validate_message(message)
        if message['kind'] != 'tool_call':
            raise ValueError('dispatcher requires tool_call')
        call_id = message['call_id']
        result_ref = self.review_ref + ':result:' + hashlib.sha256(call_id.encode()).hexdigest()[:20]
        started = self.clock()
        row = {'call_id': call_id, 'review_ref': self.review_ref, 'result_ref': result_ref,
               'source_refs': [self.proposal['observation_ref'], self.proposal['proposal_set_ref']],
               'sensor_array_refs': self.sensor_refs,
               'name': message['name'], 'status': 'invalid_arguments', 'payload': {}}
        images = []
        attempted = False
        self._pending_local = None
        if self.closed or len(self.calls) >= 6 or self.clock()-self.started >= 70:
            row.update(status='budget_exhausted', payload={'reason': 'closed/review limit/final reserve'})
        elif message['review_ref'] != self.review_ref or any(r['call_id'] == call_id for r in self.calls):
            row.update(status='source_mismatch', payload={'reason': 'wrong review or reused call ID'})
        else:
            try:
                if self.charge is not None:
                    self.charge(message['name'])
                attempted = True
                status, payload, images = self._run(message['name'], message['arguments'], result_ref)
                row.update(status=status, payload=payload)
            except SourceError as exc:
                row.update(status='source_mismatch', payload={'reason': str(exc)})
            except Exception as exc:
                row.update(status='backend_error', payload={'reason': type(exc).__name__ + ': ' + str(exc)[:200]})
        row['elapsed_s'] = self.clock()-started
        row['cost'] = {'dispatched_requests': 1, 'gpu_backend_view_inferences': 0,
                       'cache_hit': bool(row['payload'].get('cache_hit'))}
        if attempted and (row['elapsed_s'] > LIMITS['tool_timeout_s'][message['name']] or self.clock()-self.started > 70):
            # A late result cannot supply an accepted point/note or commit state.
            self.points.pop(result_ref + ':point', None)
            if message['name'] == 'memory_note' and row['status'] == 'ok':
                self.notes.pop()
            row.update(status='timeout', payload={'reason': 'late inspection result discarded'})
            images = []
        if self._pending_local is not None and row['status'] == 'ok':
            self.proposal = self._pending_local
            self.mark_refs = {self.review_ref + ':mark:' + m['mark_id']: m for m in self.proposal['marks']}
        self._pending_local = None
        row['images'] = [{'sha256': hashlib.sha256(b).hexdigest(), 'index': i} for i, b in enumerate(images)]
        self.calls.append(copy.deepcopy(row))
        self.results[result_ref] = copy.deepcopy(row)
        return copy.deepcopy(row), images

    def final(self, message):
        decision = validate_message(message)
        if self.closed or decision['kind'] != 'final_choice' or decision['review_ref'] != self.review_ref:
            raise SourceError('wrong/closed final review')
        if decision['proposal_set_ref'] != self.proposal['proposal_set_ref']:
            raise SourceError('wrong current catalogue revision')
        refs = decision['evidence_refs']
        if any(r not in self.results for r in refs):
            raise SourceError('unknown final evidence receipt')
        if not decision['veto'] and decision['phase'] == 'approach':
            mark = self._mark(self.review_ref + ':mark:' + decision['selected_mark_id'])
            eligible = [self.results[r] for r in refs if self.results[r]['status'] == 'ok'
                        and self.results[r]['name'] in PERCEPTION]
            # A projection of a different point is not evidence for this mark.
            def covers(result):
                payload = result['payload']
                if result['name'] == 'segment':
                    return any(m['mark_id'] == mark['mark_id'] for m in payload.get('marks', []))
                if result['name'] == 'local_points':
                    return payload.get('proposal_set_ref') == self.proposal['proposal_set_ref'] and any(
                        m.get('mark_ref') == self.review_ref+':mark:'+mark['mark_id'] for m in payload.get('measured_marks', []))
                return payload.get('mark_ref') == self.review_ref + ':mark:' + mark['mark_id']
            if not any(covers(r) for r in eligible):
                raise SourceError('approach requires successful current selected-mark tool evidence')
        self.closed = True
        return decision
