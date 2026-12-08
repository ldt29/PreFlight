"""Process-local EGL cleanup correction; no shared renderer files are edited.

The retired MuJoCo render context must free its GPU resources in its own GL
context. Collection can occur during another render, so restore the previously
current context afterwards. This module never reads scene/object/task state.
"""


def context_id(value):
    return int(value.address) if value else None


def release(renderer, original, egl, events=None):
    previous = egl.eglGetCurrentContext()
    display = egl.eglGetCurrentDisplay()
    draw = egl.eglGetCurrentSurface(egl.EGL_DRAW)
    read = egl.eglGetCurrentSurface(egl.EGL_READ)
    own = getattr(getattr(renderer, 'gl_ctx', None), '_context', None)
    previous_id, own_id = context_id(previous), context_id(own)
    event = {'previous_context': previous_id, 'retired_context': own_id,
             'own_bound_for_release': False, 'previous_restored': False}
    try:
        if own:
            renderer.gl_ctx.make_current()
            event['own_bound_for_release'] = True
        return original(renderer)
    finally:
        if previous and previous_id != own_id:
            event['previous_restored'] = bool(egl.eglMakeCurrent(display, draw, read, previous))
        if events is not None:
            events.append(event)


def install(events=None, expected_sources=None):
    import hashlib
    from pathlib import Path
    from robosuite.utils import binding_utils
    from robosuite.renderers.context import egl_context
    sources = {'binding_utils': hashlib.sha256(Path(binding_utils.__file__).read_bytes()).hexdigest(),
               'egl_context': hashlib.sha256(Path(egl_context.__file__).read_bytes()).hexdigest()}
    if expected_sources is not None and sources != expected_sources:
        raise ValueError('renderer source differs from validated EGL cleanup profile')
    cls = binding_utils.MjRenderContext
    if getattr(cls, '_xr1_egl_cleanup_corrected', False):
        return {'installed': True, 'already_installed': True, 'source_sha256': sources}
    original = cls.__del__
    def cleanup(renderer):
        return release(renderer, original, egl_context.EGL, events)
    cls.__del__ = cleanup
    cls._xr1_egl_cleanup_corrected = True
    return {'installed': True, 'already_installed': False, 'source_sha256': sources,
            'scope': 'Bind retired EGL context for MuJoCo resource cleanup, restore previous current context. No scene or policy change.'}
