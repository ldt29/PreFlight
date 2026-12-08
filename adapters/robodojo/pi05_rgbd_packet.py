"""Local Dojo RGB-D sensor interface, independent of any shared runtime.

Only benchmark camera RGB, optical-axis depth and public calibration cross this
boundary. The original decision panel is preserved; additional sensor panels
have explicit scales and references. No inference of identity or free space.
"""
import hashlib
import io
import json
import numpy as np
from PIL import Image, ImageDraw, ImageOps

VIEWS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
AXES = np.diag([1., -1., -1., 1.])


def camera_calibrations(camera_manager, *, env_idx=0):
    """Fresh public API calls for every view, including moving wrist cameras."""
    names=camera_manager.camera_names[env_idx];result={}
    for name in VIEWS:
        index=names.index(name)
        k=np.asarray(camera_manager.get_camera_intrinsics(index,env_idx),float)
        if k.shape!=(3,3) or np.array_equal(k,np.eye(3)):
            raise ValueError('camera intrinsics unavailable: '+name)
        result[name]={'intrinsic':k.copy(),'camera_to_world':np.asarray(
            camera_manager.get_camera_extrinsics(index,env_idx),float).copy()}
    return result


def array_ref(value):
    a = np.ascontiguousarray(value)
    return {'sha256': hashlib.sha256(a.tobytes()).hexdigest(),
            'shape': list(a.shape), 'dtype': str(a.dtype)}


def collect(vision, calibration, *, observation_ref):
    """Take explicit sensor dictionaries, not the native environment object."""
    if not observation_ref:
        raise ValueError('observation provenance missing')
    frames = {}; refs = []
    for name in VIEWS:
        rgb = np.asarray(vision[name]['color'])
        depth = np.asarray(vision[name]['depth'])
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError('policy RGB shape/type: '+name)
        if depth.dtype.kind != 'f' or depth.shape != rgb.shape[:2]:
            raise ValueError('optical-depth shape/type: '+name)
        cal = calibration[name]
        k = np.asarray(cal['intrinsic'], float)
        t = np.asarray(cal['camera_to_world'], float)
        if (k.shape != (3, 3) or not np.isfinite(k).all() or
                k[0, 0] <= 0 or k[1, 1] <= 0 or np.array_equal(k, np.eye(3)) or
                not np.allclose(k[2], [0, 0, 1])):
            raise ValueError('intrinsics unavailable: '+name)
        if (t.shape != (4, 4) or not np.isfinite(t).all() or
                not np.allclose(t[3], [0, 0, 0, 1], atol=1e-6) or
                not np.allclose(t[:3, :3].T@t[:3, :3], np.eye(3), atol=1e-4) or
                not np.isclose(np.linalg.det(t[:3, :3]), 1., atol=1e-4)):
            raise ValueError('camera pose unavailable: '+name)
        valid = np.isfinite(depth) & (depth > 0)
        frames[name] = {'rgb': rgb.copy(), 'depth_m': depth.copy(),
                        'intrinsic': k.copy(), 'world_from_optical': t@AXES}
        h, w = depth.shape
        xs = np.linspace(0, w-1, 10).round().astype(int)
        ys = np.linspace(0, h-1, 8).round().astype(int)
        grid = depth[np.ix_(ys, xs)]
        refs.append({'view': name, 'observation_ref': observation_ref,
                     'rgb': array_ref(rgb), 'depth': array_ref(depth),
                     'intrinsic_K': k.tolist(), 'world_from_optical': (t@AXES).tolist(),
                     'native_camera_axes': 'OpenGL: right/up/back',
                     'optical_camera_axes': 'CV: right/down/forward',
                     'depth_source': 'RoboDojo camera API distance_to_image_plane',
                     'depth_units': 'metres optical-axis Z, not radial range',
                     'invalid_pixels': int((~valid).sum()),
                     'metric_grid_original_pixel_x': xs.tolist(),
                     'metric_grid_original_pixel_y': ys.tolist(),
                     'metric_grid_depth_m': [[float(z) if np.isfinite(z) and z > 0 else None for z in row] for row in grid]})
    return frames, {'observation_ref': observation_ref, 'views': refs,
                    'source_capture_time_s': None,
                    'clock_scope': 'public observation receipt; sensor capture timestamp unavailable',
                    'scope': 'Camera measurements only; invalid/missing depth is not free space. No object identity, grasp, contact, collision or task outcome is certified.'}


def _project(path, frame):
    p = np.asarray(path, float)
    if p.ndim != 3 or p.shape[1:] != (2, 3) or not np.isfinite(p).all():
        raise ValueError('world TCP candidate shape/finite')
    q = (np.c_[p.reshape(-1, 3), np.ones(p.shape[0]*2)] @
         np.linalg.inv(frame['world_from_optical']).T)[:, :3]
    with np.errstate(divide='ignore', invalid='ignore'):
        uvw = q @ frame['intrinsic'].T
        uv = uvw[:, :2]/uvw[:, 2:3]
    return uv.reshape(p.shape[0], 2, 2), (np.isfinite(uv).all(axis=1) & (q[:, 2] > 0)).reshape(p.shape[0], 2)


def append_panels(original_png, frames, refs, *, candidate_world=None, candidate_ref=None):
    """A fixed 3-view RGB/optional-overlay row and metre-depth row.

    Depth display is 8-bit fixed0..3m; exact native arrays remain archived by
    the caller. An8x10 exact metric sample grid per view is delivered in JSON.
    Candidate-blind calls must pass neither a path nor a candidate reference.
    """
    if (candidate_world is None) != (candidate_ref is None):
        raise ValueError('candidate path/reference must be bound together')
    with Image.open(io.BytesIO(original_png)) as im:
        original = im.convert('RGB')
    tile_w, tile_h, label_h = 320, 240, 24
    out = Image.new('RGB', (max(original.width, tile_w*3), original.height+2*(tile_h+label_h)), 'black')
    out.paste(original, (0, 0)); draw = ImageDraw.Draw(out); delivery = []
    for index, name in enumerate(VIEWS):
        frame = frames[name]; rgb = Image.fromarray(frame['rgb']); overlay = rgb.copy()
        if candidate_world is not None:
            uv, valid = _project(candidate_world, frame); od = ImageDraw.Draw(overlay)
            for arm, color in enumerate(('yellow', 'cyan')):
                for i in range(1, len(uv)):
                    if valid[i-1:i+1, arm].all() and np.max(np.abs(uv[i-1:i+1, arm])) < 1e6:
                        od.line([tuple(x) for x in uv[i-1:i+1, arm]], fill=color, width=3)
        depth = frame['depth_m']; valid = np.isfinite(depth) & (depth > 0)
        display = np.zeros(depth.shape, np.uint8)
        display[valid] = np.rint(np.clip(depth[valid]/3., 0, 1)*254+1).astype(np.uint8)
        for row, (tile, suffix) in enumerate(((overlay, 'RGB + candidate' if candidate_world is not None else 'RGB; candidate withheld'),
                                              (Image.fromarray(display).convert('RGB'), 'depth: black invalid; 1..255 = 0..3m'))):
            y = original.height+row*(tile_h+label_h); x = index*tile_w
            fitted = ImageOps.contain(tile, (tile_w, tile_h), Image.Resampling.NEAREST)
            out.paste(fitted, (x, y+label_h)); draw.text((x+3, y+3), name+' '+suffix, fill='white')
            delivery.append({'view': name, 'kind': 'rgb' if row == 0 else 'depth_display',
                             'panel_xy': [x, y+label_h], 'delivered_image_size': list(fitted.size),
                             'native_image_size': list(tile.size), 'resize': 'nearest, aspect preserved'})
    if not np.array_equal(np.asarray(out)[:original.height, :original.width], np.asarray(original)):
        raise ValueError('original panel changed')
    meta = dict(refs, delivery=delivery, original_panel=array_ref(np.asarray(original)), candidate_overlay_ref=candidate_ref,
                candidate_overlay_scope='Unexecuted nominal TCP projection; not observed motion or identity/clearance evidence.' if candidate_world is not None else 'candidate absent',
                depth_display='fixed8-bit optical-Z0..3m, black invalid; exact8x10metric sample grid included; not a raw full-resolution metric tensor in the model prompt')
    json.dumps(meta, allow_nan=False)
    stream = io.BytesIO(); out.save(stream, format='PNG')
    return stream.getvalue(), meta
