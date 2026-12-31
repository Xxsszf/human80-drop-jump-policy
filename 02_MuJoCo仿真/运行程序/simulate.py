"""100 Hz closed-loop CPU evaluation of the complete TorchScript policy."""
import time,math,sys,json,io,hashlib,itertools
from types import SimpleNamespace
from pathlib import Path
import torch as th
from drop import m,d,mj,np
th.set_num_threads(1)
folder=Path(__file__).resolve().parents[2]/'01_最终训练模型'/'09_人体肌肉高台跳下策略'
summary=json.loads((folder/'validation_summary.json').read_text(encoding='utf8'))
for file,key in [('best_policy.pt','policy_sha256'),('training_reference.npz','training_reference_sha256')]:
    if hashlib.sha256((folder/file).read_bytes()).hexdigest()!=summary[key]:raise ValueError('Checksum mismatch: '+file)
actor=th.jit.load(io.BytesIO((folder/'best_policy.pt').read_bytes()),map_location='cpu').eval()
with np.load(folder/'training_reference.npz') as z:
    task=SimpleNamespace(com=th.from_numpy(z['com']).float(),qpos=th.from_numpy(z['qpos']).float(),init=th.from_numpy(z['init']).float())
    sid=[m.site(str(k)).id for k in z['site_names']]
foot_ids=np.array([[m.geom(key+'_'+side).id for key in ('foot_col1','foot_col3','bofoot_col1','bofoot_col2')] for side in 'rl'])
def record():
    gap=d.geom_xpos[foot_ids,2]-abs(d.geom_xmat[foot_ids,8])*m.geom_size[foot_ids,1]-m.geom_size[foot_ids,0]
    ell=[]
    for side in 'rl':
        idx=m.geom('foot_col4_'+side).id
        ell.append(d.geom_xpos[idx,2]-np.linalg.norm(d.geom_xmat[idx,6:9]*m.geom_size[idx]))
    surfaces=np.zeros((2,2),bool)
    for c in d.contact:
        if min(c.geom)<2 and c.dist<=.0002:
            name=m.geom(max(c.geom)).name
            if 'foot' in name and name[-1] in 'rl':
                surfaces[min(c.geom),'rl'.index(name[-1])]=True
    return (d.qpos.copy(),d.subtree_com[1].copy(),np.minimum(gap.min(axis=1),ell),d.act.copy(),d.qvel.copy(),d.ctrl.copy(),surfaces)
def evaluate(rows,dvx,dvy,why):
    Q,C,R,A,V,U,S=map(np.array,zip(*rows))
    t=np.arange(len(C))*.01
    platform=S[:,1].any(1)
    ground=S[:,0].any(1)
    contacts=np.where(platform)[0]
    hits=np.where(ground)[0]
    off=float(t[contacts[-1]]) if len(contacts) else 0.
    land=float(t[hits[0]]) if len(hits) else 0.
    flight_time=max(0.,land-off)
    shift=C[0,1]-C[:,1]
    j=np.array([7,12,15,21,26,29])
    track=np.sqrt(np.mean((Q[:,j]-task.qpos.numpy()[:len(t),j])**2))
    err=C-task.com.numpy()[:len(t)]
    zerr=np.sqrt(np.mean(err[:,2]**2))
    xyerr=np.sqrt(np.mean(err[:,:2]**2))
    speed=np.linalg.norm(V[-40:,:3],axis=1)
    knee=np.rad2deg(Q[:,[12,26]].mean(1))
    upright=(len(t)==341 and np.max(abs(C[-40:,2]-C[0,2]+1))<.055 and
             abs(shift[-40:]-.9389).max()<.20 and abs(C[-40:,0]).max()<.10 and
             speed.max()<.24 and knee[-40:].max()<24 and S[-40:,0].mean()>.94 and
             np.max(np.linalg.norm(Q[-40:,3:7]-Q[:1,3:7],axis=1))<.12)
    impact=int(hits[0]) if len(hits) else len(t)-1
    bend=float(knee[impact:impact+45].max())
    both=S[impact:impact+6,0].any(0).all()
    ok=(.40<=flight_time<=.65 and abs(off-1.25)<.12 and abs(land-1.78)<.13
        and both and 62<bend<122 and knee[:120].max()>25 and abs(shift[impact]-.83)<.25)
    good=bool(upright and ok and why=='end')
    score=(4*t[-1]/3.4+2*upright+3*good+math.exp(-track*5)+math.exp(-zerr*12)+math.exp(-xyerr*10)
        +math.exp(-abs(flight_time-.53)*10)+math.exp(-abs(off-1.25)*14)
        +math.exp(-abs(land-1.78)*14)+.6*math.exp(-speed.mean()*10)+.6*math.exp(-abs(bend-100)*.05))
    # Diagnostic metrics only. Pass criteria are unchanged.
    back_cm=100*(shift[190:].max()-shift[-1]) if len(t)>190 else None
    z240=float(C[240,2]*100) if len(t)>240 else None
    return dict(back_cm=None if back_cm is None else round(float(back_cm),2),z240_cm=z240,initial_velocity_xy=[float(dvx),float(dvy)],success=good,stable=bool(upright),duration=float(t[-1]),end=why,
           forward_cm=round(float(shift[-1]*100),2),knee_deg=round(bend,2),flight_s=round(flight_time,3),takeoff=round(off,3),touchdown=round(land,3),
           joint_rmse_deg=round(float(np.rad2deg(track)),3),com_z_rmse_cm=round(float(100*zerr),3),
           final_speed=float(speed.mean()),score=float(score)),(Q,C,R,A,V,U)
@th.inference_mode()
def episode(dx=0.,dy=0.):
    mj.mj_resetData(m,d)
    d.qpos[:]=task.qpos[0].numpy()
    d.qvel[:2]=[dx,dy]
    d.ctrl[:]=d.act[:]=np.tile(task.init[0].numpy(),2)
    mj.mj_forward(m,d)
    rows=[record()]
    why='end'
    for j in range(340):
        state=np.concatenate((d.qpos,d.qvel,d.act,d.subtree_com[1],d.site_xpos[sid].ravel(),[j]))
        d.ctrl[:]=actor(th.from_numpy(state).float()[None])[0].numpy()
        mj.mj_step(m,d,10)
        mj.mj_forward(m,d)
        if not np.isfinite(d.qpos).all() or any(warn.number for warn in d.warning):
            why='warning'
            break
        rows.append(record())
        if d.qpos[2]<.42 or abs(d.qpos[3:7]@task.qpos[0,3:7].numpy())<.80:
            why='fall'
            break
    return evaluate(rows,dx,dy,why)

def render(Q):
    import mujoco.viewer as viewer
    with viewer.launch_passive(m,d,show_left_ui=False,show_right_ui=False) as win:
        with win.lock():
            win.cam.distance=5.68
            win.cam.lookat[:]=[0,-.40,1.415]
            win.cam.azimuth=29
            win.cam.elevation=-12
            win.opt.sitegroup[:]=0
            win.opt.geomgroup[3:]=0
            win.opt.flags[mj.mjtVisFlag.mjVIS_TENDON]=True
        start=time.perf_counter()
        while win.is_running():
            i=min(int((time.perf_counter()-start)*100),len(Q)-1)
            with win.lock():
                d.qpos[:]=Q[i]
                d.time=i/100
                mj.mj_forward(m,d)
            win.sync()
            if i==len(Q)-1:
                time.sleep(.7)
                break
            time.sleep(.008)

if __name__=='__main__':
    result,rollout=episode()
    print('Standard',json.dumps(result),flush=True)
    ok=result['success']
    if '--view' in sys.argv:render(rollout[0])
    if '--test32' in sys.argv:
        rng=np.random.default_rng(612310930)
        rows=[episode(*v)[0] for v in rng.uniform(-.03,.03,(32,2))]
        print('Random',sum(r['success'] for r in rows),'/ 32',flush=True)
        print('Mean flight (s)',np.mean([r['flight_s'] for r in rows]))
        ok=ok and all(r['success'] for r in rows)
    raise SystemExit(0 if ok else 1)
