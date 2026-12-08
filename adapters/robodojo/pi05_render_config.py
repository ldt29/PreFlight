"""Explicit DEV rendering modes; never alter a live job or task action."""

_REDUCED={'antialiasing_mode':'Off','enable_reflections':False,
          'enable_global_illumination':False,'enable_dl_denoiser':False}


def apply(config,mode):
 if mode not in ('default','off','reduced_effects','reduced_no_dither'):raise ValueError('invalid render mode')
 if mode in ('off','reduced_effects','reduced_no_dither'):
  from omegaconf import OmegaConf
  changes={'antialiasing_mode':'Off'} if mode=='off' else _REDUCED
  for key,value in changes.items():OmegaConf.update(config,'sim.render.'+key,value,force_add=True)
 return mode


def configure_runtime(mode, settings):
 """Set renderer dithering in both arms, before the registered reset."""
 if mode=='reduced_no_dither':settings.set_float('/rtx/post/tonemap/dither',0.)


def verify_initialized(env,mode,settings=None):
 if mode not in ('default','off','reduced_effects','reduced_no_dither'):raise ValueError('invalid render mode')
 changes={} if mode=='default' else ({'antialiasing_mode':'Off'} if mode=='off' else _REDUCED)
 for key,value in changes.items():
  if getattr(env.sim_cfg.sim.render,key,None)!=value:raise RuntimeError('registered renderer setting not applied: '+key)
 if mode=='reduced_no_dither' and (settings is None or settings.get('/rtx/post/tonemap/dither') != 0.):
  raise RuntimeError('registered renderer dithering setting not applied')
