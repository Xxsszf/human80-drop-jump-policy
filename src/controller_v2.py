"""Symmetric feedback + PPO residual in 80 muscle excitation space."""
from drop import m,mj,P,np
import torch as th
import torch.nn as nn
import datetime
th.set_num_threads(1)
def mlp(n,out):
    layers=nn.Sequential(nn.Linear(n,192),nn.ELU(),nn.Linear(192,160),nn.ELU(),nn.Linear(160,128),nn.ELU(),nn.Linear(128,out))
    nn.init.orthogonal_(layers[-1].weight,.02 if out==40 else 1.)
    nn.init.zeros_(layers[-1].bias)
    return layers
class Actor(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=mlp(n,40)
    def forward(self,x):
        return self.net(x).flatten(1)*.11
class Value(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=mlp(n,1)
    def forward(self,x):
        return self.net(x).mean(1).flatten()*8.
class Task:
    def __init__(self,dev):
        self.dev=dev
        def tensor(x):return th.as_tensor(x,device=dev,dtype=th.float32)
        for k,v in np.load(P/'drive.npz').items():setattr(self,k,tensor(v))
        self.sid=th.tensor([m.site(x).id for x in ('CAL_r','TOE_r','CAL_l','TOE_l')],device=dev)
        self.j=th.tensor([7,8,9,12,15,16,17,21,22,23,26,29,30,31],device=dev)
        self.v=self.j-1
        self.sign=tensor([1.,-1.]).view(1,2,1)
        self.qscale=tensor([6.,10.,9.,5.,7.,7.,4.])
        self.vscale=tensor([.55,1.,.9,.34,.4,.5,.26])
        self.fscale=tensor([12.,11.,19.])
        self.footsign=tensor([[1.,1.,1.,1.,1.,1.],[-1.,1.,1.,-1.,1.,1.]])
        t=th.arange(341,dtype=th.float32,device=dev)
        phase=t[:,None]*tensor([.019,.04,.08,.16,.32,.015])
        def key(ti):
            return th.cat((self.qpos[ti][:,[7,12,15]],self.qvel[ti][:,[6,11,14]]*.15,self.ctrl[ti]),1)
        self.plan=th.cat((phase.sin(),phase.cos(),key(t.long()),key((t.long()+8).clamp_max(340))[:,:6],((self.gap[:,:1]-1.*(t[:,None]<=125))*4)),1)
        self.n=self.plan.shape[1]+8+7+2*(7+7+6+40)
    def obs(self,s,i):
        q,v=s.qpos,s.qvel
        target=self.qpos[i]
        delta=q-target
        dv=v-self.qvel[i]
        dq=delta.index_select(1,self.j).reshape(-1,2,7)
        vel=dv.index_select(1,self.v).reshape(-1,2,7)
        rest=th.bmm(dq+.07*vel,self.reflex[i].transpose(1,2))
        base=(self.ctrl[i,None,:]-(rest*2.1).clamp(-.25,.25)).flatten(1)
        # Heading and roll errors are mirrored in world coordinates.
        a,b=target[:,3:7],q[:,3:7]
        rot=2*(a[:,:1]*b[:,1:]-b[:,:1]*a[:,1:]-th.linalg.cross(a[:,1:],b[:,1:]))
        com=s.subtree_com[:,1]-self.com[i]
        feet=s.site_xpos.index_select(1,self.sid)-self.sites[i]
        def sym(z):return z[:,None,:].expand(-1,2,-1)
        common=th.cat((delta[:,1:3]*13,rot[:,1:2]*9,dv[:,1:3]*2.5,dv[:,4:5]*.9,com[:,1:]*18),1)
        lr=th.cat((delta[:,:1]*22,rot[:,[0,2]]*13,dv[:,:1]*4,dv[:,[3,5]]*1.4,com[:,:1]*24),1)
        limb=th.cat((dq*self.qscale,vel*self.vscale,(feet*self.fscale).reshape(-1,2,6)*self.footsign,(s.act.view(-1,2,40)-self.init[i,None,:])*5),2)
        x=th.cat((sym(self.plan[i]),sym(common),self.sign*lr[:,None,:],limb,limb.flip(1)),2)
        return x.nan_to_num().clamp_(-6.,6.),base
    def reward(self,s,i,previous_com):
        q=s.qpos
        delta=q-self.qpos[i]
        dv=s.qvel-self.qvel[i]
        dc=s.subtree_com[:,1]-self.com[i]
        feet=s.site_xpos.index_select(1,self.sid)-self.sites[i]
        ori=delta[:,3:7].square().sum(1)*4
        pos=dc[:,:2].square().sum(1)
        pose=delta.index_select(1,self.j).square().mean(1)
        foot=(feet*self.fscale).square().sum(2).mean(1)
        speed=dv[:,:3].square().sum(1)
        vel=dv.index_select(1,self.v).square().mean(1)
        dist=dc[:,2].square()
        stand=(i>278).float()
        jump=((i>=105)&(i<210)).float()
        quality=(.40/(1+ori/.012)+.55/(1+pos/.0016)+.55/(1+pose/.012)
            +.60/(1+foot*1.7)+.15/(1+vel/.85)+.36/(1+speed/.18)
            +(.52+.48*jump)/(1+dist/.0009))
        stability=.45/(1+speed/.015+vel/.12+pos/.002)
        # Positive Y points backwards. Compare position relative to the feet
        # and velocity in the world frame to the moving reference.
        cmv=(s.subtree_com[:,1]-previous_com)*100.
        cvref=(self.com[i]-self.com[i-1])*100.
        rel=dc[:,1]-feet[:,:,1].mean(1)
        back_v=cmv[:,1]-cvref[:,1]
        projected=rel+.16*back_v
        balance=1/(1+(projected/.068).square()+(dc[:,0]/.05).square())
        retreat=(projected-.018).relu()+.10*(cmv[:,1]-.04).relu()
        # Flat contact after impact, avoiding lateral ankle collapse.
        heel_err=feet[:,::2,2].square().mean(1)
        roll=delta[:,16::14].square().mean(1)
        support=1/(1+heel_err/.0012+roll/.045+foot*.30)
        # Encourage extension along the approved motion, never a rebound.
        hip=delta[:,7::14].square().mean(1)
        knee=delta[:,12::14].square().mean(1)
        extend=1/(1+hip/.12+knee/.08+ori/.065)
        climb=1/(1+dist/.012+((cmv[:,2]-cvref[:,2])/.52).square())
        low=(-dc[:,2]-.035).relu()
        impact=((i>=174)&(i<207)).float()
        grounded=((i.float()-182)/12).clamp(0,1)
        rise=((i.float()-192)/14).clamp(0,1)
        reward=.30+quality+stand*stability-.025*s.act.square().mean(1)
        reward+=impact*(.48/(1+foot)+.52/(1+ori/.018+pos/.0025))
        reward+=grounded*(1.15*balance+.86*support-.85*(retreat/.10).clamp_max(1.5))
        reward+=rise*(1.12*extend+1.15*climb-.80*(low/.18).clamp_max(1.4))
        reward+=stand*1.15*balance*extend*climb*support
        fail=(ori>.55)|(delta[:,2].abs()>.28)|(pos>.25**2)|(s.qvel.abs().amax(1)>170)|(~reward.isfinite())
        end=i>=340
        return th.where(fail,-4.,reward+end.float()*quality*1.5),fail|end

