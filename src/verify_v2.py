"""Independent CPU MuJoCo rollouts, checkpoint selection and video export."""
import sys,time,os,json,math
from types import SimpleNamespace
from controller_v2 import *
import drop as jump
from drop import d
import itertools
task=Task('cpu')
actor=Actor(task.n).eval()
test='test' in sys.argv
run=P/('bench' if test else 'run_v2')
best=run/'best.pt'
latest=run/('test.pt' if test else 'latest.pt')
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
    keys=('qpos','qvel','act','site_xpos','subtree_com')
    s=SimpleNamespace(**{key:th.from_numpy(getattr(d,key))[None].float() for key in keys})
    rows=[record()]
    why='end'
    for j in range(340):
        for key in keys:getattr(s,key)[0].copy_(th.from_numpy(getattr(d,key)))
        x,base=task.obs(s,th.tensor([j]))
        d.ctrl[:]=(base+actor(x)).clamp(0,1)[0].numpy()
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

def save_json(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2),encoding='utf8')
    os.replace(temp,path)
def validate():
    ck=th.load(latest,map_location='cpu',weights_only=True)
    actor.load_state_dict(ck['actor'])
    rows=[episode(*v)[0] for v in [(0,0),(.015,0),(-.015,0),(0,.015),(0,-.015),(.025,.025),(-.025,-.025)]]
    value=float(.42*rows[0]['score']+.58*np.mean([x['score'] for x in rows])+2*rows[0]['success'])
    decision=dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),u=ck['u'],steps=ck['steps'],score=value,passed=sum(x['success'] for x in rows),n=len(rows),episodes=rows)
    with (run/'selection.jsonl').open('a') as f:f.write(json.dumps(decision)+'\n')
    old=json.loads((run/'best.json').read_text()) if (run/'best.json').exists() else None
    if not old or (decision['passed'],rows[0]['success'],value)>(old['passed'],old['episodes'][0]['success'],old['score']):
        temp=best.with_suffix('.tmp')
        th.save(dict(actor=ck['actor'],score=value,u=ck['u'],steps=ck['steps']),temp)
        os.replace(temp,best)
        save_json(run/'best.json',decision)
        print('BEST',flush=True)
    print(decision['time'],ck['u'],value,decision['passed'],'of 7',rows[0],flush=True)
def render(rollout,summary,name):
    import imageio.v2 as io
    from PIL import ImageDraw
    Q,C,R,A,V,U=rollout
    # Only positions produced by the actual controller go to the renderer.
    np.savez_compressed(run/(name+'.npz'),qpos=Q,com=C,gap=R,activation=A,qvel=V,ctrl=U,fps=100)
    tmp=run/(name+'.tmp.mp4')
    jump.Q=Q
    jump.DT=.01
    from scipy.ndimage import gaussian_filter1d
    jump.follow=gaussian_filter1d(R.min(axis=1),5.5)
    with mj.Renderer(m,720,1280) as renderer,io.get_writer(str(tmp),fps=50,codec='libx264',quality=9,pixelformat='yuv420p',output_params=['-movflags','+faststart']) as out:
        for v in range(3):
            i0,i1=(max(0,min(len(Q)-1,round((summary['takeoff']-.50)*100))),min(len(Q),round((summary['touchdown']+.58)*100))) if v==2 and summary['flight_s']>.05 else (0,len(Q))
            for j in range(i0,i1,2 if v==0 else 1):
                im=jump.draw(renderer,j*.01,[29,5,33][v],v==2)
                dr=ImageDraw.Draw(im,'RGBA')
                def label(x,y,s,size=20,sty='reg',color='#F5F7FA',anchor='lm'):
                    dr.text((x,y),s,fill=color,font=jump.font(size,sty),anchor=anchor)
                dr.rounded_rectangle((24,25,367,256),radius=12,fill=(10,19,32,230))
                label(45,58,'1 米跳下',27,'bold')
                label(346,58,'策略实测',19,'reg','#7AE3CE','rm')
                dr.line((45,85,346,85),fill=(165,191,221,89))
                for row,(key,val) in enumerate([('仿真时间',f'{j*.01:.2f} s'),('重心相对站立',f'{(C[j,2]-C[0,2])*100:+.1f} cm'),
                    ('脚底距地面',f'{max(0.,R[j].min())*100:.1f} cm'),('平均屈膝角',f'{np.rad2deg(Q[j,[12,26]].mean()):.1f}°'),('平均肌肉激活',f'{A[j].mean():.3f}')]):
                    y=111+row*31
                    label(45,y,key,19,'reg','#BDCCDC')
                    label(346,y+1,val,22,'mono','#F5F7FA','rm')
                dr.rounded_rectangle((1012,25,1256,78),radius=10,fill=(10,19,32,230))
                label(1032,51,['斜前方','侧面','腿部特写'][v])
                label(1237,52,['1.00x','0.50x','0.25x'][v],23,'mono','#7AE3CE','rm')
                frame=np.asarray(im)
                for _ in range(2 if v==2 else 1):out.append_data(frame)
            for _ in range(12):out.append_data(frame)
    os.replace(tmp,run/(name+'.mp4'))
    import imageio_ffmpeg as ff
    print('replay',name,ff.count_frames_and_secs(str(run/(name+'.mp4'))),flush=True)
def replay(final):
    ck=th.load(best if best.exists() else latest,map_location='cpu',weights_only=True)
    actor.load_state_dict(ck['actor'])
    main,q=episode()
    print('replay',ck['u'],main,flush=True)
    name='drop_replay' if final else 'drop_progress'
    render(q,main,name)
    report=dict(update=ck['u'],steps=ck['steps'],standard=main)
    if final:
        rng=np.random.default_rng(612310930)
        tests=[episode(*v)[0] for v in rng.uniform(-.03,.03,(32,2))]
        report.update(random_completed=sum(x['success'] for x in tests),random_n=len(tests),episodes=tests)
    save_json(run/(name+'.json'),report)
if __name__=='__main__':
    if 'preview' in sys.argv or 'final' in sys.argv:replay('final' in sys.argv)
    else:validate()

