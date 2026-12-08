"""Local AGP planning service, simulator-independent and single-request-at-a-time.

The caller owns the simulator, must freeze/recheck its state, and must validate
any policy action before executing. The service cannot observe a simulator.
"""
import argparse,json,socketserver
from pathlib import Path
from agp_live_contract import prepare_request

MAX_BYTES=131072


def dispatch(planner,payload):
    if not isinstance(payload,dict):raise ValueError('JSON object required')
    required={'observation_id','state','bases','decision','fingers_m','held','evidence','horizon','policy_dt'}
    if set(payload)!=required:raise ValueError('unexpected or missing request fields')
    h=payload['horizon'];dt=payload['policy_dt']
    if type(h) is not int or not 1<=h<=50:raise ValueError('invalid horizon')
    if isinstance(dt,bool) or not isinstance(dt,(int,float)) or not .001<=dt<=.2:raise ValueError('invalid policy timestep')
    req=prepare_request(**{k:payload[k] for k in ('observation_id','state','bases','decision','fingers_m','held','evidence')})
    guide=planner.plan(req,horizon=h,policy_dt=dt,current_observation_id=lambda:req.observation_id,
                       simulator_fingerprint=lambda:'service_has_no_simulator_access')
    return {'ok':True,'observation_id':req.observation_id,'guide':guide,
            'scope':'nominal static-scene planning only; caller must freeze/recheck simulator and validate action'}


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(180)
        try:
            raw=self.rfile.readline(MAX_BYTES+1)
            if not raw or len(raw)>MAX_BYTES or not raw.endswith(b'\n'):raise ValueError('invalid request size')
            payload=json.loads(raw)
            result=dispatch(self.server.planner,payload)
        except Exception as exc:
            result={'ok':False,'error_type':type(exc).__name__,'error':str(exc)[:300]}
        self.wfile.write((json.dumps(result,allow_nan=False,separators=(',',':'))+'\n').encode())


def main():
    from agp_live_planner import LivePlanner
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--tcp-json',required=True);p.add_argument('--port',required=True,type=int);p.add_argument('--task',default='stack_bowls');a=p.parse_args()
    if not 1024<=a.port<=65535:raise ValueError('invalid local port')
    frames=json.loads(Path(a.tcp_json).read_text());tcp={arm:frames[arm]['T_link6_tcp'] for arm in ('left','right')}
    planner=LivePlanner(Path(a.root),tcp,task=a.task)
    with socketserver.TCPServer(('127.0.0.1',a.port),Handler,bind_and_activate=True) as server:
        server.planner=planner
        print('AGP_PLANNER_SERVICE_READY',flush=True)
        server.serve_forever(poll_interval=.2)
if __name__=='__main__':main()
