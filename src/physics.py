"""GPU simulation using unchanged human and 1 ms MuJoCo step."""
from drop import m,d,P,mj,np
import time,sys
import torch as th
import warp as wp
import mujoco_warp as mw
wp.config.quiet=True
wp.init()
wp.set_device('cuda:0')
stream=th.cuda.Stream()
th.cuda.set_stream(stream)
th.set_num_threads(1)
th.set_float32_matmul_precision('high')
class Sim:
    def __init__(self,n):
        self.n=n
        d.qpos[:]=np.load(P/'drop_reference.npz')['qpos'][0]
        mj.mj_forward(m,d)
        self.model=mw.put_model(m)
        self.data=mw.put_data(m,d,nworld=n,nconmax=36,njmax=128)
        for name in ('qpos','qvel','act','ctrl','actuator_length','actuator_velocity','site_xpos','subtree_com','qacc_warmstart','time'):
            setattr(self,name,wp.to_torch(getattr(self.data,name)))
        self.stream=wp.stream_from_torch(stream)
        for name,fn in [('step',mw.step),('forward',mw.forward)]:
            with wp.ScopedStream(self.stream):
                fn(self.model,self.data)
                with wp.ScopedCapture() as cap: fn(self.model,self.data)
            setattr(self,name,lambda graph=cap.graph:wp.capture_launch(graph,stream=self.stream))
    def advance(self):
        for _ in range(10):self.step()
        self.forward()
if __name__=='__main__':
    import psutil
    n=int(sys.argv[1])
    sim=Sim(n)
    q=th.as_tensor(np.load(P/'drop_reference.npz')['qpos'][0],device='cuda',dtype=th.float32)
    sim.qpos[:]=q
    sim.act.fill_(.08)
    sim.ctrl.fill_(.08)
    sim.qvel.zero_()
    sim.qacc_warmstart.zero_()
    sim.forward()
    for i in range(4):sim.advance()
    th.cuda.synchronize()
    tic=time.perf_counter()
    for i in range(20):sim.advance()
    th.cuda.synchronize()
    print('physics',n,round(20*n/(time.perf_counter()-tic)),th.cuda.mem_get_info(),psutil.virtual_memory().available,'z',sim.qpos[0,2].item())

