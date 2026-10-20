"""Standard offline AMP; fast weights, geometry and deployed inference stay FP32."""
import torch


def install(adapter,mode):
    if mode=='fp32':return lambda:None
    if mode=='tf32':
        previous=torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision('high')
        return lambda:torch.set_float32_matmul_precision(previous)
    if mode!='bf16':raise ValueError('Unknown offline training precision')
    denoiser=adapter.network.denoiser;original=denoiser.forward
    heads=['final_layer','pred_cam_head','static_conf_head']
    # Frozen Linear weights otherwise get recast independently at every DDIM
    # recomputation and retained by higher-order graphs. Store them once.
    for name,module in denoiser.named_modules():
        if isinstance(module,torch.nn.Linear) and not any(name==h or name.startswith(h+'.') for h in heads):
            module.to(dtype=torch.bfloat16)
    original_heads=[]
    for name in heads:
        head=getattr(denoiser,name)
        if not isinstance(head,torch.nn.Module):continue
        old=head.forward;original_heads.append((head,old))
        def full_precision_head(*args,_forward=old,**kwargs):
            with torch.autocast('cuda',enabled=False):
                return _forward(*[x.float() if isinstance(x,torch.Tensor) else x for x in args],**kwargs)
        head.forward=full_precision_head
    def forward(*args,**kwargs):
        with torch.autocast('cuda',dtype=torch.bfloat16):result=original(*args,**kwargs)
        return {k:v.float() if isinstance(v,torch.Tensor) and torch.is_floating_point(v) else v
                for k,v in result.items()}
    denoiser.forward=forward
    adapter.fast.handle.remove()
    def hook(module,args,output):
        # Keep the small update matrices and their sensitive gradients FP32.
        with torch.autocast('cuda',enabled=False):return adapter.fast._inject(module,args,output.float())
    adapter.fast.handle=denoiser.blocks[-1].register_forward_hook(hook)
    def restore():
        denoiser.forward=original
        for head,forward in original_heads:head.forward=forward
    return restore


def read_labels_fp32(loader,*args,**kwargs):
    previous=torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32=False
    try:return loader(*args,**kwargs)
    finally:torch.backends.cuda.matmul.allow_tf32=previous
