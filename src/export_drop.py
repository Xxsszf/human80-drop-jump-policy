"""Build the complete 165 -> 80 CPU inference module from the selected residual actor."""
import io,zipfile
from types import SimpleNamespace
from controller_v2 import Task, Actor, th, nn, P

class DropPolicy(nn.Module):
    def __init__(self,task,actor):
        super().__init__()
        self.actor=actor
        for name,v in vars(task).items():
            if isinstance(v,th.Tensor):
                self.register_buffer(name,v)
    def forward(self,z):
        s=SimpleNamespace(qpos=z[:,:35],qvel=z[:,35:69],act=z[:,69:149],
                          subtree_com=z[:,149:152].unsqueeze(1).expand(-1,2,-1),
                          site_xpos=z[:,152:164].reshape(-1,4,3))
        i=z[:,164].long().clamp(0,340)
        x,base=Task.obs(self,s,i)
        return (base+self.actor(x)).clamp(0.,1.)

def export(out):
    task=Task('cpu')
    task.sid=th.arange(4)
    ck=th.load(P/'selected'/'best.pt',map_location='cpu',weights_only=True)
    assert ck['u']==2341
    actor=Actor(task.n)
    actor.load_state_dict(ck['actor'])
    policy=DropPolicy(task,actor).eval()
    z=th.randn(7,165)
    z[:,-1]=th.tensor([0,12,125,175,180,210,339])
    buf=io.BytesIO()
    th.jit.save(th.jit.trace(policy,z),buf)
    with zipfile.ZipFile(buf) as src,zipfile.ZipFile(out,'w') as dest:
        for name in src.namelist():
            if not name.endswith('.debug_pkl'):dest.writestr(name,src.read(name))
    new=th.jit.load(io.BytesIO(out.read_bytes()),map_location='cpu')
    for x in (z,z[:1]):
        th.testing.assert_close(new(x),policy(x),atol=0,rtol=0)
    print('export ok',ck['u'])
if __name__=='__main__':export(P/'exported_policy.pt')
