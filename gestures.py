"""Rotation-independent joint-angle recognition and timed pose stability."""
import math
import numpy as np

def angle(a,b,c):
    u,v=np.asarray(a)-b,np.asarray(c)-b
    d=np.linalg.norm(u)*np.linalg.norm(v)
    return math.degrees(math.acos(float(np.clip(np.dot(u,v)/d,-1,1)))) if d>1e-8 else 0

def classify(points, sensitivity=150):
    p=np.asarray(points,dtype=float)
    fingers=[]
    for m in (5,9,13,17):
        fingers.append(angle(p[m],p[m+1],p[m+2])>=sensitivity and angle(p[m+1],p[m+2],p[m+3])>=sensitivity-10)
    states={(True,False,False,False):'Draw',(True,True,False,False):'Select',(True,True,True,False):'Erase',(True,True,True,True):'Palm',(False,False,False,False):'Pause'}
    return states.get(tuple(fingers),'Pause')

class Stability:
    def __init__(self):
        self.candidate=None; self.since=0; self.active='Pause'
    def update(self, pose, now):
        if pose != self.candidate:
            self.candidate=pose; self.since=now; self.active='Pause'
        if now-self.since >= (0.35 if pose=='Palm' else 0.12):
            self.active=pose
        return self.active
