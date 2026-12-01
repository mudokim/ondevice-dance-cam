"""A full-frame crop camera; every output pixel comes from the source frame."""
import math
import numpy as np
from .command import ema


class Camera:
 def __init__(self,width,height,config):
  self.W,self.H,self.cfg=width,height,config
  self.reset()

 def reset(self):
  self.z=float(self.cfg['base_zoom']);self.cx=self.W/2;self.cy=self.H/2;self.t_prev=None

 def update(self,t,command):
  dt=1/30 if self.t_prev is None else max(.001,min(.2,t-self.t_prev));self.t_prev=t
  if command.motion=='impact':
   # The controller already shaped a fast pulse and budgeted the crop room.
   # Extra EMA filtering previously made impacts weak and slow.
   zoom_tau=move_tau=0.
  elif command.motion=='point':
   zoom_tau=self.cfg.get('point_zoom_tau',.04);move_tau=self.cfg.get('point_camera_tau',.035)
  else:
   zoom_tau=self.cfg['zoom_tau'];move_tau=self.cfg['camera_tau']
  if getattr(command,'cut',False):zoom_tau=move_tau=0.
  self.z=max(1.,float(ema(self.z,command.zoom,dt,zoom_tau)))
  tx=(command.anchor_x+command.pan_x)*self.W;ty=(command.anchor_y+command.pan_y)*self.H
  self.cx=float(ema(self.cx,tx,dt,move_tau));self.cy=float(ema(self.cy,ty,dt,move_tau))
  theta=math.radians(getattr(command,'roll_deg',0.))
  co,si=math.cos(theta),math.sin(theta)
  # Inverse-rotated output corners must remain inside the source frame.
  rw=abs(co)*self.W+abs(si)*self.H
  rh=abs(si)*self.W+abs(co)*self.H
  self.z=max(self.z,rw/self.W,rh/self.H)
  hx,hy=rw/(2*self.z),rh/(2*self.z)
  cx=float(np.clip(self.cx,hx,self.W-hx));cy=float(np.clip(self.cy,hy,self.H-hy))
  a,b=self.z*co,self.z*si
  matrix=np.array([[a,b,self.W/2-a*cx-b*cy],[-b,a,self.H/2+b*cx-a*cy]],float)
  return matrix,(cx-hx,cy-hy,cx+hx,cy+hy)

 def render(self,frame,t,command):
  import cv2
  matrix,box=self.update(t,command)
  out=cv2.warpAffine(frame,matrix,(self.W,self.H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
  return out,box
