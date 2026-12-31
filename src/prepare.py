"""Solve a smooth muscle feedforward initialization on the approved trajectory."""
from drop import m,d,P,mj,np,coef,dst,src
from scipy.optimize import lsq_linear
from scipy.ndimage import gaussian_filter1d as smooth

trajectory=np.load(P/'drop_reference.npz')
Q=trajectory['qpos']
assert Q.shape==(681,35)
V=np.zeros((len(Q),34))
for i in range(1,len(V)-1):
    mj.mj_differentiatePos(m,V[i],.01,Q[i-1],Q[i+1])
A=smooth(np.gradient(V,.005,axis=0),1.6,axis=0)
ids=[m.site(x).id for x in ('CAL_r','TOE_r','CAL_l','TOE_l')]
jnt=np.array([7,8,9,12,15,16,17])
activations=[];reflex=[]
sites=[]
errors=[]
for i in range(0,len(Q),2):
    d.qpos[:]=Q[i]
    d.qvel[:]=V[i]
    d.act[:]=0.
    mj.mj_forward(m,d)
    sites.append(d.site_xpos[ids].copy())
    d.qacc[:]=A[i]
    target=np.empty(34)
    mj.mj_rne(m,d,1,target)
    target-=d.qfrc_passive
    # Compute contact wrench solely for the inverse problem. Simulation uses no external force.
    if trajectory['contact'][i,0]:
        ext=np.zeros((3,34))
        for k in range(3):
            for sign,side in [(-1,'r'),(1,'l')]:
                point=np.array([sign*.10,-.10-(.9389 if i>=356 else 0.),float(i<=250)])
                F=np.array([0.,k==0,k==1],dtype=float)*.5
                torque=np.array([.5*(k==2),0.,0.])
                mj.mj_applyFT(m,d,F,torque,point,m.body('calcn_'+side).id,ext[k])
        target-=np.linalg.lstsq(ext[:,:6].T,target[:6],rcond=None)[0]@ext
    B=np.eye(34)[:,jnt-1]
    B[dst-1,3]=np.polynomial.polynomial.polyval(d.qpos[src],np.polynomial.polynomial.polyder(coef,axis=0),tensor=False)*(src==12)
    moment=np.zeros((80,34))
    mj.mju_sparse2dense(moment,d.actuator_moment,d.moment_rownnz,d.moment_rowadr,d.moment_colind)
    passive=d.actuator_force.copy()
    d.act[:]=1.
    mj.mj_fwdActuation(m,d)
    gain=d.actuator_force-passive
    rhs=B.T@(target-passive@moment)
    mat=(B.T@moment.T*gain)[:,:40]
    reflex.append(mat.T@np.linalg.inv(mat@mat.T+np.diag([65,45,35,55,55,25,25])**2)@np.diag([190.,100.,70.,210.,100.,32.,8.]))
    reg=7.
    sol=lsq_linear(np.vstack([mat,np.eye(40)*reg]),np.r_[rhs,np.full(40,.046*reg)],bounds=(.012,.97),method='bvls').x
    if i in [0,210,240,250,356,360,368,382,410]:print(i,'tau',rhs.round(1),'fit',(mat@sol).round(1), 'peak',sol.max())
    activations.append(sol)
    errors.append(mat@sol-rhs)
amp=smooth(np.array(activations),1.65,axis=0)
rate=np.gradient(amp,.01,axis=0)
tau=np.where(rate>=0,.010*(.5+1.5*amp),.04/(.5+1.5*amp))
ctrl=np.clip(amp+tau*rate,.01,.95)
print(amp[0].round(3),ctrl.max())
np.savez(P/'drive.npz',qpos=Q[::2],qvel=V[::2],sites=sites,com=trajectory['com'][::2],gap=trajectory['sole_gap'][::2],init=amp,ctrl=ctrl,reflex=smooth(np.array(reflex),2.,axis=0))

