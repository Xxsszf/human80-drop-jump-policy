import verify_v2 as v
from verify_v2 import task,th,np,SimpleNamespace
import shutil
def check():
    idx=th.tensor([215,240,299])
    s=SimpleNamespace(qpos=task.qpos[idx].clone(),qvel=task.qvel[idx].clone(),act=task.init[idx].repeat(1,2),subtree_com=task.com[idx,None].repeat(1,2,1),site_xpos=th.zeros(3,v.m.nsite,3))
    s.site_xpos[:,task.sid]=task.sites[idx]
    prev=task.com[idx-1].clone()
    def score():return task.reward(s,idx,prev)[0]
    neutral=score()
    s.subtree_com[:,1,1]+=.003
    backward=score()
    s.subtree_com[:,1]=task.com[idx]
    s.subtree_com[:,1,2]-=.13
    prev[:,2]-=.13
    s.qpos[:,[7,12,21,26]]+=.32
    squat=score()
    print('neutral/backward/stuck',neutral,backward,squat)
    assert (neutral>backward).all() and (neutral>squat).all()
if __name__=='__main__':
    check()
    v.run.mkdir(exist_ok=True)
    assert not v.latest.exists()
    shutil.copyfile(v.P/'run'/'latest.pt',v.latest)
    ck=th.load(v.latest,map_location='cpu',weights_only=True)
    v.actor.load_state_dict(ck['actor'])
    a,(q,c,r,act,vel,u)=v.episode()
    print('baseline',ck['u'],ck['steps'],a)
    assert len(q)>=198 and np.isfinite(q).all()
    np.savez(v.run/'impact.npz',q=q[159:198],v=vel[159:198],act=act[159:198])
    v.save_json(v.run/'baseline.json',dict(u=ck['u'],steps=ck['steps'],standard=a))
