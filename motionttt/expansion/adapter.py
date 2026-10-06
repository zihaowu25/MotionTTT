"""Video-local fast weights over frozen motion denoiser features."""
import torch
import torch.nn.functional as F
from motionttt.backbones.diffusion_adapter import DiffusionAdapter

KINDS=('original','nested96','rank192','distributed','middle','ffn')

class MotionFastWeights(DiffusionAdapter):
    def __init__(self,provider,kind='original',seed=20261005):
        if kind not in KINDS:raise ValueError(kind)
        super().__init__(provider,rank=96,seed=seed)
        self.handle.remove();self.handles=[];self.kind=kind;self.seed=seed
        blocks=self.process.model.model.transformer_blocks
        count=len(blocks)
        if kind=='distributed' and count<3:raise ValueError('Need three original blocks')
        indices=list(range(count-3,count)) if kind=='distributed' else [(count-1)//2 if kind=='middle' else count-1]
        ranks=[32]*3 if kind=='distributed' else [192 if kind=='rank192' else 96]
        self.total_rank=sum(ranks);self.rank=self.total_rank;self.bases=[];self.layer_specs=[]
        gen=torch.Generator(device='cpu').manual_seed(seed)
        shared=None
        if kind=='distributed':shared=torch.linalg.qr(torch.randn(512,96,generator=gen),mode='reduced').Q
        offset=0
        for j,(index,rank) in enumerate(zip(indices,ranks)):
            target=blocks[index]
            dimension=512
            if kind=='ffn':
                target=target.feedforward.block[-1];dimension=target.in_features
                if target.out_features!=512:raise ValueError('Unexpected FFN output dimension')
            if shared is not None:basis=shared[:,offset:offset+rank]
            else:
                width=192 if kind in ('nested96','rank192') else rank
                basis=torch.linalg.qr(torch.randn(dimension,width,generator=gen),mode='reduced').Q[:,:rank]
            self.bases.append(basis.to(provider.device).detach())
            self.layer_specs.append({'layer':index,'rank':rank,'input_dimension':dimension,'offset':offset,'native_ffn':kind=='ffn'})
            self.handles.append(target.register_forward_hook(self._make_hook(j,offset,rank,kind=='ffn')))
            offset+=rank
        self.basis=self.bases[0]
    def _make_hook(self,index,offset,rank,native):
        def hook(module,inputs,output):
            if self.weight is None:return output
            hidden=inputs[0] if native else F.layer_norm(output,(512,))
            return output+(hidden@self.bases[index])@self.weight[:,offset:offset+rank].T
        return hook
    def initial_weight(self):
        return torch.zeros(512,self.total_rank,device=self.provider.device,requires_grad=True)
    def close(self):
        for handle in self.handles:handle.remove()
        self.handles=[]
    def spec(self):return {'kind':self.kind,'seed':self.seed,'fast_parameters':512*self.total_rank,'layers':self.layer_specs}
