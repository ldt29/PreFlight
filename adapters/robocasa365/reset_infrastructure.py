"""Source-bound process-local repair for identity-ordered counter reset regions.

No policy or task-specific behavior. The official candidate region sequence is
uniqued in encounter order instead of hashing XML Element identities. Candidate
membership, uniform choice, placement tests and retries remain official.
"""
import hashlib,inspect,json,pathlib,textwrap,types

def install(profile_path=None):
 from robocasa.models.fixtures.counter import Counter
 import robocasa.models.fixtures.counter as module
 candidate_path=pathlib.Path(profile_path) if profile_path else pathlib.Path(__file__).with_name('ENVIRONMENT_PROFILE.json')
 if candidate_path.is_file():
  profile=json.loads(candidate_path.read_text())
 else:
  profile={'profile_id':'deterministic_counter_reset_order_v1','installed_sources':{}}
 if getattr(Counter,'_resetinfra_profile',None):
  if Counter._resetinfra_profile != profile['profile_id']:raise RuntimeError('different reset profile already installed')
  return profile
 for path,expected in profile.get('installed_sources',{}).items():
  actual=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
  if actual!=expected:raise RuntimeError(f'reset infrastructure source mismatch: {path}')
 old=Counter.get_reset_regions
 source=textwrap.dedent(inspect.getsource(old))
 before='valid_geoms = list(set(valid_geoms))'
 after='valid_geoms = list(dict.fromkeys(valid_geoms))'
 if source.count(before)!=1:raise RuntimeError('official deduplication source changed')
 fixed=source.replace(before,after)
 namespace=dict(vars(module))
 exec(compile(fixed,str(pathlib.Path(__file__).with_name('counter_get_reset_regions_fixed.py')),'exec'),namespace)
 Counter.get_reset_regions=namespace['get_reset_regions']
 Counter._resetinfra_profile=profile['profile_id']
 return profile
