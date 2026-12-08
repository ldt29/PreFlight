"""Public camera API depth deliveries, shared across RoboCasa task prompts.

Prepared helper only until wired in a separately registered sensor version.
It does not select a target, decide guidance or modify any policy RGB input.
"""
import hashlib
import json
import math
import numpy as np
from PIL import Image, ImageDraw
from xr1_general_sensors import metric_depth

DISPLAY_MIN_M = .05
DISPLAY_MAX_M = 3.
PALETTE = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140],
                    [94, 201, 98], [253, 231, 37]], dtype=float)
RULE_MARKER = '\nNative RGB-D sensor interface: '


def depth_delivery(name, raw_depth, clip_m):
    if name not in ('left', 'right', 'wrist'):
        raise ValueError('depth view must be a policy camera')
    metric = metric_depth(raw_depth, clip_m)
    valid = np.isfinite(metric) & (metric >= DISPLAY_MIN_M) & (metric <= DISPLAY_MAX_M)
    intensity = np.zeros(metric.shape)
    intensity[valid] = np.log(metric[valid]/DISPLAY_MIN_M)/np.log(DISPLAY_MAX_M/DISPLAY_MIN_M)
    knots = np.linspace(0, 1, len(PALETTE))
    rgb = np.stack([np.interp(intensity, knots, PALETTE[:,i]) for i in range(3)],axis=-1)
    rgb[~valid] = 0
    image = Image.fromarray(np.rint(rgb).astype(np.uint8));draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 255, 32),fill='black')
    draw.text((3, 2),name.upper()+' depth(m), logarithmic; invalid black',fill='white')
    for i,distance in enumerate((.05,.1,.2,.5,1.,3.)):
        t = np.log(distance/DISPLAY_MIN_M)/np.log(DISPLAY_MAX_M/DISPLAY_MIN_M)
        color = tuple(int(round(np.interp(t,knots,PALETTE[:,j]))) for j in range(3))
        x=3+i*42;draw.rectangle((x,16,x+10,26),fill=color);draw.text((x+12,16),str(distance),fill='white')
    source = {'left':'video.robot0_agentview_left_depth',
              'right':'video.robot0_agentview_right_depth',
              'wrist':'video.robot0_eye_in_hand_depth'}[name]
    metadata = {'source':source,'depth_source':'native benchmark camera API',
                'raw_depth_sha256':hashlib.sha256(np.ascontiguousarray(raw_depth).tobytes()).hexdigest(),
                'native_depth_convention':'normalized OpenGL optical-axis z buffer',
                'metric_conversion':'near/(1-zbuffer*(1-near/far))',
                'clip_m':list(map(float,clip_m)), 'raw_shape':list(np.shape(raw_depth)),
                'image_shape':[256,256,3], 'metric_units':'m',
                'invalid_policy':'nonfinite/out-of-[0,1] API values stay unavailable; no interpolation',
                'display_range_m':[DISPLAY_MIN_M,DISPLAY_MAX_M],'display_scale':'logarithmic',
                'valid_metric_pixels':int(np.isfinite(metric).sum()),
                'displayed_valid_pixels':int(valid.sum()),
                'display_legend_rows':[0,32], 'candidate_conditioned':False,
                'scope':'Current first-visible-surface sensor depth; not hidden surfaces, identity, contact, IK or collision evidence.'}
    if name in ('left','right'):
        from xr1_general_sensors import STEREO, CALIBRATION_SOURCE
        focal=256/(2*math.tan(math.radians(60.)/2))
        pos,quat=STEREO[name]
        calibration={'source':CALIBRATION_SOURCE,'parent_frame':'mobilebase0_support',
                     'position_base_m':pos,'quaternion_base_wxyz':quat,
                     'native_camera_axes':'MuJoCo x-right,y-up,z-backward',
                     'image_axes':'pixel x-right,y-down; optical depth positive forward',
                     'intrinsics':[[focal,0.,128.],[0.,focal,128.],[0.,0.,1.]],
                     'native_image_size':[256,256],'crop_resize':'none'}
        metadata['calibration']=calibration
        metadata['calibration_ref']=hashlib.sha256(json.dumps(calibration,sort_keys=True).encode()).hexdigest()
    return np.asarray(image), metadata


def additional_wide_depths(depths, clip_m):
    """Add the two currently missing reviewer depth views; wrist unchanged.

    Each API-available wide view is delivered explicitly; unavailable API depth
    is recorded separately rather than replaced with synthetic geometry.
    """
    deliveries=[];metadata={}
    for name in ('left','right'):
        if depths.get(name) is None:
            metadata[name]={'available':False,'source':'native benchmark camera API','reason':'API depth absent'}
            continue
        image,record=depth_delivery(name,depths[name],clip_m)
        deliveries.append((name+'_metric_depth',image));metadata[name]={'available':True,**record}
    return deliveries,metadata


def augment(prompt, image_inputs, depths, clip_m):
    """Same candidate-independent sensor addition for every guided arm.

    Existing source RGB/overlay/tile order is a byte-preserved prefix. This
    helper is not an agent reviewer and has no access to candidate or feedback.
    """
    deliveries,metadata=additional_wide_depths(depths,clip_m)
    available={name:metadata[name]['available'] for name in ('left','right')}
    if deliveries:
        prompt += (RULE_MARKER+'the extra left_metric_depth/right_metric_depth images, when available, '
                   'are current public camera API depth for the corresponding unmodified wide RGB views. '
                   'They share the displayed logarithmic meter legend with wrist depth and have no candidate marker. '
                   'Each pixel is first-visible-surface optical-axis depth in that camera, not EE distance, '
                   'hidden-surface depth, target identity, holding, contact or clearance. '
                   'Image axes differ between cameras; relative edit axes remain the current wrist axes. '
                   'Black display pixels are unavailable or outside0.05..3m, never evidence of free space. '
                   'The frozen VLA inputs are unchanged.\nAPI-wide-depth availability: '+json.dumps(available,sort_keys=True))
    return prompt,list(image_inputs)+deliveries,metadata
