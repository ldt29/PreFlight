"""RoboCasa365 V01 entry wrapper with deterministic counter reset and timed SAM proposals."""
import hashlib,json,os,runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO_ROOT=ROOT.parents[1]
for p in (str(REPO_ROOT), str(ROOT/'runtime'), str(ROOT/'guide'), str(ROOT/'deploy'), str(ROOT/'eval_utils')):
    if p not in sys.path:
        sys.path.insert(0, p)
receipt_path=ROOT/'SOURCE_RECEIPT.json'
if receipt_path.is_file():
    receipt=json.loads(receipt_path.read_text())
    for rel,sha in receipt['source_sha256'].items():
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=sha:raise RuntimeError('launched source changed: '+rel)
import gymnasium as gym
original=gym.make
def make(*args,**kwargs):
    from reset_infrastructure import install
    profile=install()
    out=Path(sys.argv[sys.argv.index('--output')+1])
    env_profile_path=ROOT/'ENVIRONMENT_PROFILE.json'
    (out/'environment_profile_receipt.json').write_text(json.dumps({
        'profile_id':profile['profile_id'],
        'profile_sha256':hashlib.sha256(env_profile_path.read_bytes()).hexdigest() if env_profile_path.is_file() else None,
        'new_seed_mapping_not_original_equivalent':True,
        'constructor_kwargs':kwargs,
        'source_receipt_sha256':hashlib.sha256(receipt_path.read_bytes()).hexdigest() if receipt_path.is_file() else None,
    },indent=2))
    return original(*args,**kwargs)
gym.make=make
import xr1_v15_point_agent
from latency_sam import TimedSamProposals
xr1_v15_point_agent.SamProposals=TimedSamProposals
runpy.run_path(str(ROOT/'frozen_composite_episode.py'),run_name='__main__')
