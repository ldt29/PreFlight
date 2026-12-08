"""Run CPU perception in a fresh subprocess, outside the simulator process."""
import atexit,base64,io,json,os,select,subprocess,sys
from pathlib import Path
import numpy as np
from PIL import Image

class DetectorClient:
    def __init__(self,timeout=120):
        self.timeout=timeout;env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env['HF_HUB_OFFLINE']='1';env['TRANSFORMERS_OFFLINE']='1'
        self.process=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('detector_worker.py'))],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=None,env=env,text=True,bufsize=1)
        atexit.register(self.close)
        if self._read().get('status')!='READY':raise RuntimeError('detector did not become ready')
    def _read(self):
        ready,_,_=select.select([self.process.stdout],[],[],self.timeout)
        if not ready:raise TimeoutError('detector response timeout')
        line=self.process.stdout.readline()
        if not line:raise RuntimeError('detector exited unexpectedly')
        return json.loads(line)
    def detect(self,array,prompt):
        image=Image.fromarray(np.array(array,dtype=np.uint8,copy=True)).convert('RGB');buf=io.BytesIO();image.save(buf,format='PNG')
        self.process.stdin.write(json.dumps({'op':'detect','png':base64.b64encode(buf.getvalue()).decode('ascii'),'prompt':prompt})+'\n');self.process.stdin.flush()
        response=self._read()
        if response.get('status')!='PASS':raise RuntimeError('detector failed: '+str(response.get('error')))
        return response['detections']
    def close(self):
        if self.process.poll() is not None:return
        try:self.process.stdin.write('{"op":"close"}\n');self.process.stdin.flush();self.process.wait(timeout=10)
        except (BrokenPipeError,subprocess.TimeoutExpired):
            self.process.terminate()
            try:self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
