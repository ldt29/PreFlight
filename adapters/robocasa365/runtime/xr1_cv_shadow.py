"""Diagnostic-only OpenCV workload on policy-visible frames; outputs unused."""
import numpy as np
import cv2

def observe(videos, previous):
 out={}
 for key,history in videos.items():
  gray=cv2.cvtColor(np.asarray(history)[-1],cv2.COLOR_RGB2GRAY)
  if key in previous:
   points=np.array([[[64.,64.]],[[128.,128.]],[[192.,192.]]],dtype=np.float32)
   cv2.calcOpticalFlowPyrLK(previous[key],gray,points,None)
  out[key]=gray.copy()
 return out
