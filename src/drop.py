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
base=Path(os.getenv('MYO_HUMAN_DIR',P.parent/'model'))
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
eq=m.eq_type==mj.mjtEq.mjEQ_JOINT
dst=m.jnt_qposadr[m.eq_obj1id[eq]]
src=m.jnt_qposadr[m.eq_obj2id[eq]]
coef=m.eq_data[eq,:5].T
rx=lambda x: Rot.from_rotvec([x,0,0])
rz=lambda x: Rot.from_rotvec([0,0,x])
neutral=rz(-np.pi/2)
R0=np.array([[0,0,-1],[-1,0,0],[0,1,0]])
idx=np.array([7,8,9,12,15,16])
def pose(alpha,leg):
    d.qpos[:3]=0
    d.qpos[3:7]=(rx(alpha)*neutral).as_quat()[[3,0,1,2]]
    d.qpos[idx]=leg
    d.qpos[idx+14]=leg
    d.qpos[dst]=np.polynomial.polynomial.polyval(d.qpos[src],coef,tensor=False)
    d.qpos[dst]=np.clip(d.qpos[dst],m.jnt_range[m.eq_obj1id[eq],0],m.jnt_range[m.eq_obj1id[eq],1])
    mj.mj_kinematics(m,d)
    mj.mj_comPos(m,d)
def stance(k,alpha,tilt,xcom,seed=None):
    # xcom is forward of the calcaneus origin in neutral stance.
    R=rx(tilt-.01295).as_matrix()@R0
    heel_y=.247*(np.cos(tilt)-1)-.02*np.sin(tilt)
    foot=d.body('calcn_r')
    def cost(u):
        pose(alpha,[u[0],u[1],u[2],k,u[3],u[4]])
        A=foot.xmat.reshape(3,3)@R.T
        return [A[2,1],A[0,2],A[1,0],foot.xpos[0]+.103,d.subtree_com[1,1]-foot.xpos[1]+heel_y+xcom]
    init=[alpha+.6*k,-.03,0,.4*k-tilt,0] if seed is None else seed
    sol=root(cost,init)
    assert max(np.abs(cost(sol.x)))<1e-6,sol
    mj.mj_fwdPosition(m,d)
    floor=min(c.dist for c in d.contact if 0 in c.geom)
    q=d.qpos.copy()
    q[1]=heel_y-foot.xpos[1]
    q[2]=-floor
    return q, (d.subtree_com[1]+q[:3]),sol.x
G=9.81
TO=1.25
AIR=.53
TD=TO+AIR
DT=.005
total=3.4
times=np.arange(round(total/DT)+1)*DT
def solve_deg(v):
    return stance(*np.deg2rad(v[:3]),v[3])[:2]
def Hmatrix(q):
    d.qpos[:]=q
    mj.mj_fwdPosition(m,d)
    H=np.zeros((3,m.nv))
    mj.mj_angmomMat(m,d,H,1)
    return H[0]
def diff(qa,qb,dt):
    v=np.zeros(m.nv)
    mj.mj_differentiatePos(m,v,dt,qa,qb)
    return v

start=np.array([22,12,18,.305])
end=np.array([29,13,21,-.035])
vx=1.13
advance=vx*AIR+start[3]-end[3]
def jump():
    upright=[8,4,0,.095]
    def spline(knots,s,e):
        return CubicSpline([t for t,v in knots],[v for t,v in knots],bc_type=((1,s),(1,e)))
    zero=np.zeros(4)
    up=spline([(-.89,upright),(-.62,[14,9,0,.102]),(-.38,[32,17,0,.129]),(-.22,[45,22,0,.17]),(-.15,[45,22,1,.192]),(-.09,[39,19,5,.224]),(-.045,[31,15,10,.259]),(0,start)],zero,[-200,-50,200,vx])
    air=spline([(0,start),(.055,[17,10,23,.34]),(.16,[39,15,18,.272]),(.30,[52,20,10,.147]),(.44,[36,14,18,.018]),(.51,[25,11,26,-.036]),(AIR,end)],[-200,-50,200,vx],[430,160,-465,.5])
    land=spline([(0,end),(.016,[45,19,10,-.017]),(.035,[60,25,3,.001]),(.057,[74,32,0,.019]),(.087,[88,40,0,.037]),(.119,[96,44,0,.05]),(.16,[100,45,0,.06]),(.26,[95,44,0,.074]),(.399,[83,40,0,.089]),(.65,[47,24,0,.091]),(.9,[15,8,0,.095]),(1.12,upright)], [1110,350,-830,vx],zero)
    states=[]
    for ti in times:
        t=round(ti-TO,6)
        u=round(ti-TD,6)
        v=up(max(-.89,t)) if t<=0 else (air(t) if u<0 else land(min(1.12,u)))
        if t<0: v[2]=max(0.,v[2]) if t>-.22 else 0.
        if u>=.057:v[2]=0.
        states.append(solve_deg(v))
    Q,C=map(np.array,zip(*states))
    first,last=round(TO/DT),round(TD/DT)
    Q[:first+1,2]+=1.
    Q[last:,1]-=advance
    z0=C[first,2]+1.
    vz=(C[last,2]-z0)/AIR+.5*G*AIR
    print('launch',vx,vz,'foot advance',advance)
    frames=np.arange(first,last+1)
    spin=[]
    for j in frames:
        H=Hmatrix(Q[j])
        dq=diff(Q[max(first,j-1)],Q[min(j+1,last)],DT*(1 if j in (first,last) else 2))
        unit=diff(Q[j],rotate(Q[j],1.e-5),1.e-5)
        spin.append((-H@dq,H@unit))
    a,b=np.array(spin).T
    integral=lambda x:cumulative_trapezoid(x,dx=DT,initial=0)
    L=-integral(a/b)[-1]/integral(1/b)[-1]
    angles=integral((L+a)/b)
    print('air rotation (deg)',np.rad2deg(angles[::10]))
    for j,r in zip(frames[1:-1],angles[1:-1]):
        t=times[j]-TO
        goal=np.array([0.,-start[3]-vx*t,z0+vz*t-.5*G*t*t])
        Q[j]=rotate(Q[j],r)
        Q[j,:3]=goal+rx(r).apply(Q[j,:3]-C[j])
    return Q
def rotate(q,r):
    out=q.copy()
    out[3:7]=(rx(r)*Rot.from_quat(q[[4,5,6,3]])).as_quat()[[3,0,1,2]]
    return out
def audit(Q):
    C=[];R=[];A=[];S=[]
    for ti,q in zip(times,Q):
        d.qpos[:]=q
        mj.mj_forward(m,d)
        C.append(d.subtree_com[1].copy())
        pairs=[]
        for side in 'rl':
            vals=[]
            for key in ('foot_col1_','foot_col3_','bofoot_col1_','bofoot_col2_'):
                g=m.geom(key+side)
                vals.append(d.geom(g.id).xpos[2]-abs(d.geom(g.id).xmat[8])*g.size[1]-g.size[0])
            pairs.append(min(vals))
        R.append(pairs)
        A.append(np.min([c.dist for c in d.contact if min(c.geom)<2]+[1.]))
        S.append(d.site('TOE_r').xpos.copy())
    R,C,S=map(np.array,(R,C,S))
    for j in range(1,m.njnt):
        q=Q[:,m.jnt_qposadr[j]]
        lo,hi=m.jnt_range[j]
        if q.min()<lo-1e-6 or q.max()>hi+1e-6:print('LIMIT',m.joint(j).name,q.min(),q.max(),lo,hi)
    ground=(times<=TO)|(times>=TD)
    print('support',R[ground].min(),R[ground].max(),'penetration',min(A),'toe shift',np.ptp(S[ground],axis=0))
    print('apex',np.ptp(C[:,2]),max(C[:,2])-C[0,2],R.max())
    f=np.gradient(np.gradient(C[:,2],DT),DT)/G+1
    print('force estimate',f.min(),f.max(),times[f.argmin()],times[f.argmax()])
    print('min contact distance',min(A),'at',times[np.argmin(A)])
    print('min flight clearance',min(A[251:356]))
    print('forces at transitions',f[245:255], f[352:370])
    assert min(A)>-1e-5
    return C,R
from PIL import Image,ImageDraw,ImageFont
def draw(r,t,az=-4,close=False):
    j=int(round(t/DT))
    d.qpos[:]=Q[j]
    mj.mj_forward(m,d)
    opt=mj.MjvOption()
    opt.sitegroup[:]=0
    opt.geomgroup[3:]=0
    opt.flags[mj.mjtVisFlag.mjVIS_TENDON]=True
    cam=mj.MjvCamera()
    cam.distance=2.75 if close else 5.68
    cam.lookat[:]=[0,-1.04,.69+follow[j]*.87] if close else [0,-.40,1.415]
    cam.azimuth=az
    cam.elevation=-6 if close else (-12 if az>20 else -6)
    r.update_scene(d,camera=cam,scene_option=opt)
    return Image.fromarray(r.render())

from functools import lru_cache
@lru_cache(maxsize=None)
def font(size,weight='reg'):
    name={'reg':'msyh.ttc','bold':'msyhbd.ttc','mono':'consola.ttf'}[weight]
    return ImageFont.truetype(str(Path(os.environ['WINDIR'])/'Fonts'/name),size)
def display(r,j,view):
    az=[29,5,33][view]
    im=draw(r,times[j],az,view==2)
    dr=ImageDraw.Draw(im,'RGBA')
    t=times[j]
    stage='台上站立' if t<.36 else '屈膝准备' if t<1.06 else '向前蹬离' if t<=TO else '腾空' if t<1.43 else '下落' if t<TD else '落地缓冲' if t<1.96 else '起身' if t<2.9 else '站稳'
    white='#F5F7FA'
    gray='#BDCCDC'
    mint='#7AE3CE'
    def label(p,s,size=21,style='reg',color=white,anchor='lm'):
        dr.text(p,s,fill=color,font=font(size,style),anchor=anchor)
    dr.rounded_rectangle((24,25,367,247),radius=12,fill=(10,19,32,230))
    label((45,58),'1 米跳下',27,'bold')
    label((346,58),'运动学参考',19,'reg',gray,'rm')
    dr.line((45,85,346,85),fill=(165,191,221,89))
    label((45,112),stage,22,'bold',mint)
    label((346,113),f'{t:4.2f} s',22,'mono',white,'rm')
    for row,(key,value) in enumerate([('重心高度变化',f'{(C[j,2]-C[0,2])*100:+.1f} cm'),('脚底距地面',f'{max(0.,R[j].min())*100:.1f} cm'),('屈膝角度',f'{np.rad2deg(Q[j,12]):.1f}°')]):
        pos=151+row*34
        label((45,pos),key,19,'reg',gray)
        label((346,pos+1),value,22,'mono',white,'rm')
    dr.rounded_rectangle((1012,25,1256,78),radius=10,fill=(10,19,32,230))
    label((1032,51),['斜前方','侧面','腿部特写'][view],20,'reg')
    label((1237,52),['1.00x','0.50x','0.25x'][view],23,'mono',mint,'rm')
    return im
def output():
    import imageio.v2 as io
    with mj.Renderer(m,720,1280) as r:
        if 'preview' in sys.argv:
            for j,v in [(0,0),(298,1),(389,2),(355,0),(389,1),(337,2),(286,2),(356,2),(495,2)]:
                display(r,j,v).resize((832,468)).save(P/f'preview{j}_{v}.jpg',quality=94)
            return
        with io.get_writer(str(P/'drop_review.mp4'),fps=50,codec='libx264',quality=9,pixelformat='yuv420p',output_params=['-movflags','+faststart']) as video:
            for v,ids in enumerate([range(0,680,4),range(80,630,2),range(286,610)]):
                for j in ids:
                    video.append_data(np.asarray(display(r,j,v)))
def main():
    global Q,C,R,follow
    Q=jump()
    C,R=audit(Q)
    from scipy.ndimage import gaussian_filter1d
    follow=gaussian_filter1d(R.min(axis=1),11)
    flags=(times<=TO)|(times>=TD)
    assert np.abs(R[flags]-(times[flags,None]<=TO)).max()<1e-5 and R.min()>-1e-5
    assert np.all(R[~flags]>0)
    assert np.max(np.abs(Q[0,3:]-Q[-1,3:]))<1e-6
    assert np.max(np.abs(Q[:,7:]-np.clip(Q[:,7:],m.jnt_range[1:,0],m.jnt_range[1:,1])))<1e-6
    np.savez_compressed(P/'drop_reference.npz',time=times,qpos=Q,com=C,sole_gap=R,contact=np.repeat(flags[:,None],2,axis=1),fps=1/DT,takeoff=TO,touchdown=TD)
    if 'audit' not in sys.argv:output()
if __name__=='__main__':
    main()




