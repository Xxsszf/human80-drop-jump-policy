"""1 m drop jump. Kinematic preview only, no learning."""
from pathlib import Path
import os, sys, json
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import root
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
from scipy.integrate import cumulative_trapezoid
import mujoco as mj
P=Path(__file__).resolve().parent
base=Path(os.getenv('MYO_HUMAN_DIR',P/'model'))
xml=ET.parse(base/'human.xml')
w=xml.find('worldbody')
for e in list(w):
    if e.tag!='body': w.remove(e)
xml.find('size').attrib={'memory':'6M','nkey':'4','nuser_jnt':'1'}
a=xml.find('asset')
for e in list(a):
    if e.tag=='hfield' or e.get('name') in ('meshscene','logo') or e.get('type')=='skybox':a.remove(e)
ET.SubElement(w,'geom',name='floor',type='plane',size='0 0 .1',material='matfloor')
EDGE=.30
ET.SubElement(w,'geom',name='platform',type='box',size='.77 .68 .5',pos=f'0 {.68-EDGE} .5',rgba='.245 .34 .43 1')
ET.SubElement(w,'geom',name='rim',type='box',size='.771 .681 .015',pos=f'0 {.68-EDGE} .967',rgba='.45 .90 .81 1',contype='0',conaffinity='0')
xml.find('visual/global').attrib.update(offwidth='1600',offheight='900',fovy='34')
ET.SubElement(w,'light',pos='1 -3 5',dir='-.23 .45 -1',diffuse='.32 .32 .32',specular='.1 .1 .1',directional='true')
assets={Path(e.get('file')).name:(base/'assets'/e.get('file')).read_bytes() for e in a if e.get('file')}
m=mj.MjModel.from_xml_string(ET.tostring(xml.getroot(),encoding='unicode'),assets)
d=mj.MjData(m)
with np.load(base/'compiled_corrections.npz') as data:
    for key in data:
        if key.startswith('geom_'):getattr(m,key)[3:]=data[key][4:]
        elif key.startswith('site_'):getattr(m,key)[:]=data[key][1:]
        elif key not in ('bvh_aabb','cam_mat0','cam_poscom0','cam_quat','light_poscom0'):getattr(m,key)[:]=data[key]
m.vis.headlight.ambient[:]=.43
m.tendon_width[:]=.005
m.tendon_rgba[:]=[.96,.28,.32,1.]
m.mat_reflectance[:]=0
mj.mj_forward(m,d)
