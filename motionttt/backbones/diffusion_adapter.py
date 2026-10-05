"""Functional adaptation inside an isolated, frozen external motion denoiser.

The upstream forward, guidance and DDIM implementation are used unchanged.
Replay states contain frozen model trajectories from masked inputs, never labels.
"""
from contextlib import contextmanager
import copy
import importlib
import torch
import torch.nn.functional as F
from motionttt.contracts import MotionPrediction, MotionProposal

class DiffusionAdapter:
    def __init__(self, provider, rank=96, location='denoiser', seed=20261005):
        if location not in ('denoiser','condition') or not 0 < rank <= 512:
            raise ValueError('Unsupported adapter location or rank')
        self.provider=provider; self.process=provider.model.ws_model
        self.rank=rank; self.location=location; self.weight=None
        generator=torch.Generator(device='cpu').manual_seed(seed)
        basis=torch.randn(512,rank,generator=generator)
        self.basis=torch.linalg.qr(basis,mode='reduced').Q.to(provider.device).detach()
        wrapper=self.process.model
        target=(wrapper.model.transformer_blocks[-1] if location=='denoiser'
                else wrapper.time_aligned_conditioning[0].mlp_lod)
        self.handle=target.register_forward_hook(self._inject)
    def _inject(self, module, inputs, output):
        if self.weight is None:return output
        hidden=F.layer_norm(output,(512,))
        return output+(hidden @ self.basis) @ self.weight.T
    def initial_weight(self):
        return torch.zeros(512,self.rank,device=self.provider.device,requires_grad=True)
    @contextmanager
    def active(self, weight):
        if self.weight is not None:raise RuntimeError('Nested/concurrent adapter activation')
        self.weight=weight
        try:yield
        finally:self.weight=None
    def close(self):self.handle.remove()
    @staticmethod
    def clone_batch(batch):return {k:v.clone() for k,v in batch.items()}
    def _input_batch(self, context):
        context.validate();c=context.to(self.provider.device)
        if c.features is None or c.allowed.shape[1]!=595:raise ValueError('Real masked features and topology required')
        raw=self.provider.confidence_scale*c.confidence/(1-c.confidence).clamp_min(torch.finfo(c.confidence.dtype).eps)
        valid=c.allowed & (c.confidence>0) & torch.isfinite(c.uv).all(-1) & c.frame_valid[:,None]
        points=torch.where(valid[...,None],torch.cat((c.uv,raw[...,None]),-1),torch.zeros(len(c.uv),595,3,device=c.uv.device))
        return {'lo6d_mesh2d':points[None].float(),'imgfeat':c.features.reshape(len(c.frame_ids),-1,1024)[None].float(),
                'cam_k':c.K[None].float(),'cam_motion':torch.linalg.inv(c.T_camera_from_world)[None,:,:3,:].float(),
                'valid_frame':valid.any(-1)[None].float(),'body_height':torch.tensor([-1.],device=c.uv.device)}
    def prepare(self, task, seed, replay_steps=(999,799,399)):
        """Label-free lifting and frozen world sampling, including original guidance."""
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            with torch.no_grad():
                batch=self.provider.model.recon_cs_motion(self._input_batch(task.context),self.provider.steps,self.provider.cs_guidance)
                batch=self.process.prep(batch)
            trajectory=[]
            def capture(module,args):
                x,t=args[:2]
                discrete=(t*self.process.steps()).round().long()
                if int(discrete[0]) in replay_steps:trajectory.append({'x':x.detach().clone(),'t':discrete.detach().clone()})
            handle=self.process.model.register_forward_pre_hook(capture)
            try:sample=self.sample(batch,None)
            finally:handle.remove()
        if len(trajectory)!=len(replay_steps):raise RuntimeError('Frozen replay schedule mismatch')
        prediction=self.decode(sample,batch,task.context.root_weights,filter_output=True)
        return {'batch':{k:v.detach() for k,v in batch.items()},'trajectory':trajectory,
                'baseline_mesh':prediction.mesh_world.detach(),'root_weights':task.context.root_weights.detach()}
    def sample(self,batch,weight):
        with self.active(weight):
            with torch.no_grad():
                cond=self.process.model.prepare_cond(self.clone_batch(batch),batch['lo6d_mesh_lift'].shape[1])
            guidance=self.provider.model.ws_guidance(batch,scale=list(self.provider.ws_guidance))
            return self.process.ddim(shape=(1,batch['lo6d_mesh_lift'].shape[1],1788),steps=self.provider.steps,
                                     cfg_weight=0,zero_noise=True,guidance_fn=guidance,guidance_type='x0',**cond)
    def replay(self,cache,weight,index):
        state=cache['trajectory'][index]
        with self.active(weight):
            cond=self.process.model.prepare_cond(self.clone_batch(cache['batch']),state['x'].shape[1])
            x0=self.process(state['x'],state['t'],**cond)
        return self.decode(x0,cache['batch'],cache['root_weights'],filter_output=False)
    def decode(self,x0,batch,root_weights,filter_output):
        sample={'lo6d_mesh_1':x0[...,:-3],'lo6d_vel_1':x0[...,-3:],
                'lo6d_root_1':batch['lo6d_root_lift'],'valid_frame':batch['valid_frame']}
        # The upstream chain is no_grad; its constituent inverses are differentiable.
        for processor in reversed(self.process.prep.preprocessors):
            sample=processor._unapply_preprocessor(sample)
        world=sample['lo6d_mesh_1']
        if filter_output:world=importlib.import_module('src.utils.eval_utils').mesh_fft(world,self.provider.cutoff_freq)
        world=world[0]
        roots=torch.einsum('n,tnc->tc',root_weights,world)
        steps=torch.cat((torch.zeros_like(roots[:1]),roots[1:]-roots[:-1]),0)
        return MotionPrediction(world-roots[:,None],steps,roots,world,None)
    def generate(self,cache,weight,*,fixed_root=True):
        pred=self.decode(self.sample(cache['batch'],weight),cache['batch'],cache['root_weights'],True)
        if fixed_root:
            roots=torch.einsum('n,tnc->tc',cache['root_weights'],cache['baseline_mesh'])
            steps=torch.cat((torch.zeros_like(roots[:1]),roots[1:]-roots[:-1]),0)
            return MotionPrediction(pred.centered_mesh,steps,roots,pred.centered_mesh+roots[:,None],None),pred.root_world
        return pred,pred.root_world
