"""Lossless compact feedback history with detached record accessors."""
import json,zlib
from policy_feedback_memory import FeedbackMemory as _FeedbackMemory

class FeedbackMemory(_FeedbackMemory):
 def replace_execution(self,executed,guide):
  from copy import deepcopy
  import math
  if self._pending is None:raise ValueError('no pending action block')
  if len(executed)!=16 or any(len(row)!=12 for row in executed):raise ValueError('expected16x12 execution plan')
  values=[[float(x) for x in row] for row in executed]
  if not all(math.isfinite(x) for row in values for x in row) or not isinstance(guide,dict):raise ValueError('invalid execution record')
  self._pending['executed']=values;self._pending['guide']=deepcopy(guide)
  self._pending['max_abs_action_delta']=max(abs(x-y) for a,b in zip(self._pending['candidate'],values) for x,y in zip(a,b))
 def observe(self,**kwargs):
  super().observe(**kwargs)
  record=self._records[-1]
  payload=json.dumps(record,allow_nan=False,separators=(',',':')).encode('utf-8')
  self._records[-1]=(bool(record['guide'].get('active')),zlib.compress(payload))
 @staticmethod
 def _decode(item):return json.loads(zlib.decompress(item[1]))
 def snapshot(self):return [self._decode(item) for item in self._records]
 def latest(self):
  if not self._records:raise ValueError('no feedback records')
  return self._decode(self._records[-1])
 def recent(self,limit):
  if type(limit) is not int or limit<1:raise ValueError('invalid limit')
  return [self._decode(item) for item in self._records[-limit:]]
 def guided_recent(self,limit):
  if type(limit) is not int or limit<1:raise ValueError('invalid limit')
  found=[]
  for item in reversed(self._records):
   if item[0]:
    found.append(item)
    if len(found)==limit:break
  return [self._decode(item) for item in reversed(found)]
