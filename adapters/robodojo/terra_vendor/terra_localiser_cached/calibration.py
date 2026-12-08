"""DEV-only monotone reliability calibration; absent calibration pauses guidance."""
import math

class Calibrator:
    def __init__(self, bins, *, confidence_floor=.5, max_strength=100):
        if not bins or not 0<=confidence_floor<=1 or max_strength<0:raise ValueError('invalid calibrator')
        self.bins=bins;self.floor=float(confidence_floor);self.max_strength=float(max_strength)
    def predict(self, raw):
        if not math.isfinite(raw) or not 0<=raw<=1:raise ValueError('invalid raw confidence')
        return next((b['probability'] for b in self.bins if raw<=b['upper']),self.bins[-1]['probability'])
    def strength(self, raw):
        c=self.predict(raw);return {'confidence':c,'lambda':0. if c<self.floor else self.max_strength*c,'pause_reason':'low confidence' if c<self.floor else None}
    @classmethod
    def fit_dev(cls, samples, *, error_threshold_m=.05, min_samples=20, confidence_floor=.5):
        if len(samples)<min_samples:raise ValueError('insufficient independent DEV samples to calibrate')
        rows=sorted((float(x['raw_confidence']),float(x['error_m'])<=error_threshold_m) for x in samples)
        if any(not math.isfinite(c) or not 0<=c<=1 or not math.isfinite(float(s['error_m'])) or float(s['error_m'])<0 for (c,_),s in zip(rows,sorted(samples,key=lambda x:float(x['raw_confidence'])))):raise ValueError('invalid sample')
        # Pool adjacent violators: a nondecreasing empirical success probability.
        pools=[]
        for c,success in rows:
            pools.append([c,int(success),1])
            while len(pools)>1 and (pools[-2][0]==pools[-1][0] or pools[-2][1]/pools[-2][2]>pools[-1][1]/pools[-1][2]):
                b=pools.pop();a=pools.pop();pools.append([b[0],a[1]+b[1],a[2]+b[2]])
        bins=[{'upper':c,'probability':n/d,'count':d} for c,n,d in pools]
        return cls(bins,confidence_floor=confidence_floor)

class Tools3DCalibrator:
    """Adapter for a task- and pipeline-locked TOOLS3D DEV artifact."""
    def __init__(self, artifact, *, task, pipeline_signature):
        from terra_confidence import guidance_scale
        if artifact.get('task')!=task or artifact.get('pipeline_signature')!=pipeline_signature or artifact.get('fit_split')!='dev':raise ValueError('calibration provenance mismatch')
        if artifact.get('training_examples',0)<20 or artifact.get('training_episodes',0)<10:raise ValueError('insufficient artifact training data')
        if artifact.get('confidence_floor')!=0:raise ValueError('raw-score floor prohibited; gate calibrated confidence downstream')
        self.artifact=artifact;self.task=task;self.signature=pipeline_signature;self._guidance_scale=guidance_scale
    def predict(self, raw):
        # The artifact's raw-score floor is zero. The caller gates the returned
        # calibrated probability against its DEV-selected confidence floor.
        return self._guidance_scale(raw,self.artifact,task=self.task,pipeline_signature=self.signature)['g']
