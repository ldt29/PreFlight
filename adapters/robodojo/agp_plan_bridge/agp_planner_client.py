"""Bounded localhost client for the AGP planning service; no execution."""
import json,socket

MAX_BYTES=1_000_000


def request_plan(payload,*,port,timeout=180.,current_observation_id):
    if not isinstance(payload,dict) or not isinstance(payload.get('observation_id'),str) or not payload['observation_id']:
        raise ValueError('valid observation id required')
    if type(port) is not int or not 1024<=port<=65535:raise ValueError('invalid local port')
    if not callable(current_observation_id):raise ValueError('current observation check required')
    if current_observation_id()!=payload['observation_id']:raise ValueError('stale observation before planning')
    encoded=(json.dumps(payload,allow_nan=False,separators=(',',':'))+'\n').encode()
    if len(encoded)>131072:raise ValueError('request exceeds service limit')
    with socket.create_connection(('127.0.0.1',port),timeout=timeout) as s:
        s.settimeout(timeout);s.sendall(encoded)
        with s.makefile('rb') as f:raw=f.readline(MAX_BYTES+1)
    if not raw or len(raw)>MAX_BYTES or not raw.endswith(b'\n'):raise ValueError('invalid response size')
    result=json.loads(raw)
    if result.get('ok') is not True:raise ValueError('planner rejected request')
    guide=result.get('guide')
    if not isinstance(guide,dict) or result.get('observation_id')!=payload['observation_id'] or guide.get('observation_id')!=payload['observation_id']:
        raise ValueError('planner observation mismatch')
    if not isinstance(guide.get('stage_guard'),dict) or guide['stage_guard'].get('ok') is not True:
        raise ValueError('planner stage guard rejected')
    if current_observation_id()!=payload['observation_id']:raise ValueError('stale observation after planning')
    return guide
