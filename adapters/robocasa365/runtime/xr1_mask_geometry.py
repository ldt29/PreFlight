"""Deterministic current-mask geometry; model receives no geometry-writing API."""
import numpy as np
from scipy.ndimage import minimum_filter, maximum_filter, binary_erosion


def functional_pixel(camera, proposal):
    """Nearest mask-interior pixel to mask centroid; preserves 5x5/.01m checks.

    This generic visible-part centroid is NOT a grasp-pose/part-accuracy proof.
    Ring holes, background depth and mask edges cannot be selected as centroid.
    """
    mask = np.asarray(proposal['mask'], bool)
    depth = camera['depth_m']
    if mask.shape != (256, 256) or depth is None:
        raise ValueError('mask/depth unavailable')
    valid = np.isfinite(depth) & (depth >= .05) & (depth <= 3)
    low = minimum_filter(np.where(valid, depth, -np.inf), size=5, mode='constant', cval=-np.inf)
    high = maximum_filter(np.where(valid, depth, np.inf), size=5, mode='constant', cval=np.inf)
    inside = binary_erosion(mask, structure=np.ones((5, 5)), border_value=0)
    safe = inside & np.isfinite(low) & np.isfinite(high) & (high-low <= .01)
    points = np.argwhere(safe)
    if not len(points):
        raise ValueError('selected mask has no existing-threshold depth interior')
    center = np.argwhere(mask).mean(axis=0)
    y, x = points[np.argmin(np.sum((points-center)**2, axis=1))]
    return int(x), int(y)


def functional_pixel_mask_support(camera, proposal):
    """v1.5 DEV foreground support, explicitly different from old whole patch.

    No interpolation or synthesized depth: select a real mask pixel nearest its
    centroid. Nine nearest foreground samples within9x9 must be native finite
    .05..3m and span <=.01m. No scan for a more permissive distant patch.
    """
    mask = np.asarray(proposal['mask'], bool)
    depth = camera['depth_m']
    if mask.shape != (256,256) or depth is None or not mask.any():
        raise ValueError('mask/depth unavailable')
    pixels = np.argwhere(mask); center = pixels.mean(axis=0)
    y,x = pixels[np.argmin(np.sum((pixels-center)**2,axis=1))]
    offsets = pixels-np.array([y,x])
    local = pixels[np.max(np.abs(offsets),axis=1)<=4]
    local = local[np.argsort(np.sum((local-np.array([y,x]))**2,axis=1),kind='stable')][:9]
    if len(local)!=9:
        raise ValueError('selected mask has fewer than9 local foreground samples')
    values = depth[local[:,0],local[:,1]]
    if not np.isfinite(values).all() or np.any(values<.05) or np.any(values>3):
        raise ValueError('invalid native mask foreground depth')
    if float(values.max()-values.min())>.01:
        raise ValueError('mask foreground local depth discontinuity')
    return int(x),int(y)


def lift_mark(camera, proposal, *, depth_profile='whole_patch_v14'):
    from xr1_general_sensors import array_sha
    if proposal['rgb_sha'] != array_sha(camera['rgb']):
        raise ValueError('mask RGB provenance mismatch')
    if proposal['mask_sha'] != array_sha(np.asarray(proposal['mask'], bool)):
        raise ValueError('mask content provenance mismatch')
    functions={'whole_patch_v14':functional_pixel,
               'mask_foreground_v15_dev':functional_pixel_mask_support}
    if depth_profile not in functions:
        raise ValueError('unregistered depth support profile')
    x, y = functions[depth_profile](camera, proposal)
    optical = np.linalg.solve(camera['intrinsics'], [x, y, 1.])*camera['depth_m'][y, x]
    world = camera['world_from_camera'] @ np.r_[optical, 1.]
    if not np.isfinite(world).all():
        raise ValueError('nonfinite mask point')
    return world[:3], {'camera': camera['name'], 'mark': proposal['mark'],
                       'pixel_xy': [x, y], 'mask_sha': proposal['mask_sha'],
                       'depth_support_profile':depth_profile}


def current_depth_consistency(sensor, world, source_views):
    """Occlusion-aware current depth reprojection, not an identity certificate.

    A closer observed surface occludes this point; it cannot independently
    confirm its identity/accuracy. A point in observed free space contradicts
    the calibrated source. Unknown auxiliary views are never positive evidence.
    """
    rows=[]
    for c in sensor.cameras:
        camera=np.linalg.solve(c['world_from_camera'],np.r_[world,1.])
        row={'camera':c['name'],'status':'unavailable'}
        if camera[2]>.02:
            uv=c['intrinsics']@camera[:3];uv=uv[:2]/uv[2]
            if np.isfinite(uv).all() and (uv>=0).all() and (uv<255.5).all() and c['depth_m'] is not None:
                x,y=np.rint(uv).astype(int);depth=float(c['depth_m'][y,x])
                if np.isfinite(depth) and .05<=depth<=3:
                    delta=float(camera[2]-depth)
                    row.update(pixel_xy=[int(x),int(y)],point_optical_depth_m=float(camera[2]),
                               observed_depth_m=depth,point_minus_observed_depth_m=delta,
                               status='occluded' if delta>.02 else 'free_space_contradiction' if delta<-.02 else 'consistent_surface')
        rows.append(row)
    if any(r['status']=='free_space_contradiction' for r in rows):
        raise ValueError('current multiview depth free-space contradiction')
    if any(r['camera'] in source_views and r['status']!='consistent_surface' for r in rows):
        raise ValueError('selected mask point is not supported by its current visible depth')
    if not any(r['camera']!=source_views[0] and r['status'] in ('consistent_surface','occluded') for r in rows):
        raise ValueError('no checkable current auxiliary camera depth')
    return rows


class MaskGeometry:
    """Two-view current-point consensus then bounded current-weighted filtering.

    Failed/veto reviews clear the filter, never returning an old target. No
    observation-age cutoff. Repeated source cannot accumulate fictitious trust.
    """
    def __init__(self, *, depth_profile='whole_patch_v14',consistency_profile='two_mask_centroids'):
        if depth_profile not in ('whole_patch_v14','mask_foreground_v15_dev'):
            raise ValueError('unregistered depth support profile')
        self.depth_profile=depth_profile
        if consistency_profile not in ('two_mask_centroids','reprojection_occlusion_v15_dev'):
            raise ValueError('unregistered multiview consistency profile')
        self.consistency_profile=consistency_profile
        self.previous = None

    def clear(self):
        self.previous = None

    def ground(self, sensor, answer, by_camera, observation_ref):
        try:
            if answer['mode'] != 'select' or answer['phase'] != 'approach' or answer['identity_status'] != 'consistent' or answer['confidence'] <= .6:
                raise ValueError('identity/confidence/approach gate')
            if answer['observation_ref'] != observation_ref:
                raise ValueError('geometry observation provenance')
            cameras = {c['name']: c for c in sensor.cameras}
            points, receipts = [], []
            seen = set()
            for item in answer['marks']:
                name = item['camera']
                if name in seen:
                    raise ValueError('geometry needs independent views')
                seen.add(name)
                matches = [p for p in by_camera[name] if p['mark'] == item['mark']]
                if len(matches) != 1:
                    raise ValueError('geometry mark binding')
                p, receipt = lift_mark(cameras[name], matches[0],depth_profile=self.depth_profile)
                points.append(p); receipts.append(receipt)
            required=2 if self.consistency_profile=='two_mask_centroids' else 1
            if len(points) < required:
                raise ValueError('two current visible part masks required')
            points = np.asarray(points)
            spread = float(np.max(np.linalg.norm(points[:, None]-points[None], axis=-1)))
            if spread > .02:
                raise ValueError('multiview part point disagreement exceeds2cm')
            current = points.mean(axis=0)
            source_views=[r['camera'] for r in receipts]
            if self.consistency_profile=='reprojection_occlusion_v15_dev':
                current_depth_consistency(sensor,current,source_views)
            identity = (answer['object'], answer['part'])
            filtered = current.copy()
            if self.previous is not None:
                old_identity, old_point, old_ref = self.previous
                if identity == old_identity and observation_ref != old_ref:
                    if np.linalg.norm(current-old_point) > .03:
                        raise ValueError('temporal current-point disagreement exceeds3cm')
                    filtered = .5*current+.5*old_point
            checks=(current_depth_consistency(sensor,filtered,source_views)
                    if self.consistency_profile=='reprojection_occlusion_v15_dev' else None)
            self.previous = (identity, current.copy(), observation_ref)
            base = np.linalg.solve(sensor.world_from_base, np.r_[filtered, 1.])[:3]
            return {'target_world_m': filtered.tolist(), 'target_base_m': base.tolist(),
                    'current_unfiltered_world_m': current.tolist(), 'view_spread_m': spread,
                    'observation_ref': observation_ref, 'sources': receipts,
                    'consistency_profile':self.consistency_profile,'current_multiview_depth_checks':checks,
                    'scope': 'visible mask-centroid surface point, not grasp/IK/collision certification'}
        except Exception:
            self.clear()
            raise
