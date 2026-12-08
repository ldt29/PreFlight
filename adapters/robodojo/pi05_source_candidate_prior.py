"""Candidate-visible source-query context; never an object-identity decision."""
import json
import math
import copy


def summarize(paths, width, height):
    """Compact nominal head-image projections, not predicted observations."""
    result = {}
    for arm, path in paths.items():
        if arm not in ('left', 'right') or len(path) < 1:
            raise ValueError('invalid candidate path')
        indices = sorted({0, len(path) // 3, 2 * len(path) // 3, len(path) - 1})
        samples = []
        for i in indices:
            row = path[i]
            if len(row) != 3 or not all(math.isfinite(float(x)) for x in row):
                raise ValueError('nonfinite candidate projection')
            x, y, z = map(float, row)
            samples.append({'prefix_step': i + 1, 'head_xy': [round(x, 2), round(y, 2)], 'in_front_of_camera': z > 0., 'inside_head_image': z > 0. and 0. <= x < width and 0. <= y < height})
        result[arm] = samples
    return {'head_image_size_wh': [width, height], 'arms': result, 'scope': 'unexecuted frozen VLA nominal grasp-center projection in original head-image pixels; approximate public robot/camera geometry, NOT an observed future, object identity, contact, grasp, safety or task success'}


def grounding_prior(prior):
    """Use resolution-independent coordinates for the320x240 grounding image.

    Initial role reviewers retain the original head-pixel prior. This adapter
    changes its representation only; no policy observations or points move.
    """
    if prior is None:
        return None
    width,height=prior['head_image_size_wh']
    if type(width) is not int or type(height) is not int or min(width,height)<=0:
        raise ValueError('invalid original head-image size')
    arms=copy.deepcopy(prior['arms'])
    for samples in arms.values():
        for sample in samples:
            x,y=map(float,sample['head_xy'])
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError('nonfinite grounding prior')
            sample['head_xy']=[round(x/width*1000.,2),round(y/height*1000.,2)]
    return {'coordinate_system':'normalized_1000','source_head_image_size_wh':[width,height],'arms':arms,
            'scope':'unexecuted nominal frozen VLA jaw paths; head_xy is normalized0–1000 across image width/height, consistent before or after grounding-image resize. Not object identity, contact or future observations.'}


def source_query(instruction, destination, excluded, candidate_prior=None, *, source_hypothesis=None):
    text = (instruction + ' Follow any order explicitly required by the task. '
            'Infer the next relevant movable source from the task and the currently visible arrangement. '
            'The destination itself is never the object to pick. If no eligible object is visible mark none. '
            'Also include other clearly visible eligible source objects and the visible destination as unselected candidates, so distinct-object identity can be checked. Mark only the chosen source as target; do not invent an occluded object. '
            'Give each physical object a short distinctive visible singular label, rather than a collection name. '
            'Exclude previously completed or unresolved visual hypotheses: ' + ', '.join(sorted(excluded)) + '. '
            'Current destination hypothesis (unverified): ' + destination + '. ')
    if source_hypothesis is not None:
        if not isinstance(source_hypothesis, str) or not source_hypothesis.strip():
            raise ValueError('source hypothesis must be a nonempty description')
        text += ('Agent nominated source hypothesis (unverified; may describe a collection): '
                 + json.dumps(source_hypothesis.strip(), ensure_ascii=False) + '. '
                 'Restrict source matching to this nomination. If it describes several objects, choose at most one currently visible eligible member using task order, the visible arrangement and any supplied candidate context. '
                 'Do not substitute the destination or an object outside the nomination. If no member can be identified clearly, mark none. '
                 'This nomination is not identity truth and does not confirm a grasp, placement or motion. ')
    text += ('If supplied below, the unexecuted VLA candidate prior uses normalized0–1000 head-image coordinates across width/height, not future observations. '
                 'Use both arms\' nominal paths only when supplied, as uncertain context for which source the candidate is approaching. '
                 'Do not choose a source merely by its left-to-right order or assume the candidate is correct. '
                 'Task meaning and current visible identity take precedence; ambiguous sources remain unconfirmed. '
                 'A null prior supplies no candidate information; do not invent a path. '
                 'Candidate prior: ' + json.dumps(grounding_prior(candidate_prior), separators=(',', ':'), allow_nan=False))
    return text
