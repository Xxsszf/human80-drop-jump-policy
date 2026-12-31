import os,sys,time,json,math,psutil,subprocess
from physics import Sim
from controller_v2 import *
from pathlib import Path
dev='cuda'
def card():
    text=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw','--format=csv,noheader,nounits'],creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),text=True).splitlines()[0]
    used,total,util,temp,power=map(float,text.split(','))
    return dict(freeMB=int(total-used),GPU=util,degC=temp,W=power,RAMMB=int(psutil.virtual_memory().available/1048576))
def train(n,trial=0):
    th.manual_seed(311226 if trial else int(time.time())%10000000)
    run=P/('bench' if trial else 'run_v2')
    run.mkdir(exist_ok=True)
    task=Task(dev)
    actor,critic=Actor(task.n).to(dev),Value(task.n).to(dev)
    lr=.000015
    opt=th.optim.Adam(actor.parameters(),lr=lr,fused=True)
    cv=th.optim.Adam(critic.parameters(),lr=.0008,fused=True)
    path=run/('test.pt' if trial else 'latest.pt')
    u=steps=0
    if path.exists() and (not trial or 'resume' in sys.argv):
        ck=th.load(path,map_location='cpu',weights_only=True)
        actor.load_state_dict(ck['actor'])
        critic.load_state_dict(ck['critic'])
        opt.load_state_dict(ck['opt'])
        cv.load_state_dict(ck['cv'])
        u,steps,lr=ck['u'],ck['steps'],ck['lr']
        if 'recovery_start' not in ck:
            lr=min(lr,2e-5)
            opt.param_groups[0]['lr']=lr
        print('resumed',n,u,steps)
    recovery_start=ck.get('recovery_start',steps) if u else steps
    with np.load(run/'impact.npz') as replay:
        qbank,vbank,abank=[th.as_tensor(replay[k],device=dev,dtype=th.float32) for k in ('q','v','act')]
    print('v2 recovery reward + impact resets',recovery_start)
    def save():
        tmp=path.with_suffix('.tmp')
        th.save(dict(actor=actor.state_dict(),critic=critic.state_dict(),opt=opt.state_dict(),cv=cv.state_dict(),u=u,steps=steps,lr=lr,n=n,recovery_start=recovery_start),tmp)
        os.replace(tmp,path)
    H=32
    s=Sim(n)
    idx=th.zeros(n,dtype=th.long,device=dev)
    start=idx.clone()
    age=idx.clone()
    @th.no_grad()
    def reset(mask,spread):
        r=th.rand(n,device=dev)
        def rnd(lo,hi):return th.randint(lo,hi,(n,),device=dev)
        # Full starts, prelaunch, late flight and progressively later recovery.
        goal=th.where(r<.21,0,rnd(0,42))
        goal=th.where(r>.42,rnd(65,120),goal)
        goal=th.where(r>.52,rnd(150,179),goal)
        goal=th.where(r>.63,rnd(184,260),goal)
        # Sample actual muscle states near impact, in addition to ideal poses.
        replay=r>.84
        goal=th.where(replay,rnd(159,198),goal)
        k=(goal-159).clamp(0,38)
        start.copy_(th.where(mask,goal,start))
        idx.copy_(th.where(mask,goal,idx))
        age.masked_fill_(mask,0)
        s.time.masked_fill_(mask,0.)
        q0=th.where(replay[:,None],qbank[k],task.qpos[idx])
        v0=th.where(replay[:,None],vbank[k],task.qvel[idx])
        v0[:,:2]+=th.randn(n,2,device=dev).clamp(-2,2)*spread*(r>.18)[:,None]
        a0=th.where(replay[:,None],abank[k],task.init[idx].repeat(1,2))
        for dest,src in [(s.qpos,q0),(s.qvel,v0),(s.act,a0),(s.ctrl,a0),(s.qacc_warmstart,0.)]:
            dest.copy_(th.where(mask[:,None],src,dest))
        s.forward()
    reset(idx==0,.008)
    def buf(*extra):return th.empty((H,n,*extra),device=dev)
    obs,mu,eps,val,re,done,adv=buf(2,task.n),buf(80),buf(80),buf(),buf(),buf(),buf()
    data=th.zeros(4,device=dev)
    x,base=task.obs(s,idx)
    print('ready',n,x.shape,card(),flush=True)
    tic=time.time()
    last=0
    first=u
    rates=[]
    while trial or not (run/'stop.flag').exists():
        tick=time.perf_counter()
        sigma=.0045+.004*math.exp(-(steps-recovery_start)/120000000.)
        spread=.008+.019*min(1.,steps/250000000)
        with th.no_grad():
            data.zero_()
            for j in range(H):
                obs[j].copy_(x)
                mu[j].copy_(actor(x))
                val[j].copy_(critic(x).flatten())
                eps[j].normal_()
                s.ctrl.copy_((base+mu[j]+sigma*eps[j]).clamp(0,1))
                previous_com=s.subtree_com[:,1].clone()
                s.advance()
                idx.add_(1)
                age.add_(1)
                r,stop=task.reward(s,idx,previous_com)
                re[j].copy_(r)
                done[j].copy_(stop)
                standing=(start<42)&stop
                data+=th.stack([stop.sum(),(age*stop).sum(),standing.sum(),(standing&(idx==340)).sum()])
                reset(stop,spread)
                x,base=task.obs(s,idx)
            tail=critic(x).flatten()
            gae=0.
            for j in reversed(range(H)):
                gae=re[j]-val[j]+(1-done[j])*.993*(tail+.975*gae)
                adv[j].copy_(gae)
                tail=val[j]
            returns=(adv+val).flatten()
            weight=(adv.flatten()-adv.mean())/(adv.std()+1e-6)
        X,M,E=obs.flatten(0,1),mu.flatten(0,1),eps.flatten(0,1)
        kls=[]
        for epoch in range(4):
            for ix in th.randperm(n*H,device=dev).split(min(8192,n*H//4)):
                xb=X[ix]
                shift=(actor(xb)-M[ix])/sigma
                kl=.5*shift.square().sum(1)
                kls.append(kl.detach().mean())
                ratio=((shift*E[ix]).sum(1)-kl).clamp(-8,8).exp()
                policy=-th.minimum(weight[ix]*ratio,weight[ix]*ratio.clamp(.8,1.2)).mean()
                loss=(critic(xb).flatten()-returns[ix]).square().mean()
                opt.zero_grad(set_to_none=True)
                cv.zero_grad(set_to_none=True)
                (policy+loss).backward()
                nn.utils.clip_grad_norm_(actor.parameters(),1.)
                nn.utils.clip_grad_norm_(critic.parameters(),2.)
                opt.step()
                cv.step()
            if th.stack(kls[-4:]).mean().item()>.055:break
        if not kls:break
        kl=th.stack(kls).mean().item()
        if not math.isfinite(kl+loss.item()+re.mean().item()):raise ArithmeticError('invalid update')
        lr=float(np.clip(lr*(.75 if kl>.03 else 1.12 if kl<.010 else 1),2e-7,1.5e-4))
        opt.param_groups[0]['lr']=lr
        u+=1
        steps+=n*H
        rate=n*H/(time.perf_counter()-tick)
        rates.append(rate)
        now=time.time()
        if trial or u-first<=4 or u%10==0:
            count,total,fc,fin=data.tolist()
            stats=card()
            print(time.strftime('%H:%M:%S'),'iter',u,'steps',steps,'sps',int(rate),
                  'reward %.3f len %.1f full %d/%d kl %.4f lr %.2g vf %.2f'%(re.mean(),total/max(1,count),fin,fc,kl,lr,loss.item()),stats,flush=True)
            if stats['freeMB']<680 or stats['RAMMB']<900 or stats['degC']>=86:raise RuntimeError('resource reserve')
        if now-last>=45:
            save()
            last=now
        if trial and u-first>=trial:break
    save()
    if trial:
        record=dict(n=n,median=round(float(np.median(rates[1:]))),rates=[int(r) for r in rates],**stats)
        (run/f'{n}.json').write_text(json.dumps(record))
        print(record)
    print('saved',path,u,steps)
if __name__=='__main__':
    train(int(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 0)

