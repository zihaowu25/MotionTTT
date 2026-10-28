"""Support-count TTT with same-W microchunk gradient accumulation."""
import argparse,contextlib,copy,dataclasses,gc,hashlib,math,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
import torch
import ttt_horizon_common as io
HORIZON=ROOT/'assets/runs/ttt_horizon_v1'
COUNTS=(1,2,4,8)
def read(p):return io.read(p)
def sha(p):return io.sha(p)
def write(p,x):return io.write(p,x)
def digest(x):return io.digest(x)
def milestones(n):return sorted({0,3,10,24//n})
def actual(rows):return sum(bool(r.get('successful_update')) for r in rows)
def tree_sha(value):
    h=hashlib.sha256()
    def visit(x):
        if isinstance(x,torch.Tensor):
            a=x.detach().cpu().contiguous().numpy();h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
        elif isinstance(x,np.ndarray):h.update(str(x.dtype).encode());h.update(str(x.shape).encode());h.update(x.tobytes())
        elif dataclasses.is_dataclass(x):
            for f in dataclasses.fields(x):h.update(f.name.encode());visit(getattr(x,f.name))
        elif isinstance(x,dict):
            for k in sorted(x):h.update(str(k).encode());visit(x[k])
        elif isinstance(x,(list,tuple)):
            for v in x:visit(v)
        else:h.update(repr(x).encode())
    visit(value);return h.hexdigest()
@contextlib.contextmanager
def preserve_rng():
    state=io.rng_state()
    try:yield
    finally:io.restore_rng(state)
class GradientFailure(ValueError):
    def __init__(self,message,details):super().__init__(message);self.details=details
def accumulated_gradient(weight,count,chunk_size,chunk_losses):
    """One backward per bounded chunk; all chunks use unchanged W."""
    before=weight._version
    total=torch.zeros_like(weight);records=[];loss_sum=0.;forwards=backwards=equivalent=0;start=time.monotonic()
    try:
        for first in range(0,count,chunk_size):
            indices=list(range(first,min(first+chunk_size,count)));begin=time.monotonic()
            forwards+=len(indices);losses=chunk_losses(weight,indices);assert len(losses)==len(indices)
            pending=[]
            for j,(loss,diagnostics) in enumerate(losses):
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite support loss')
                value=float(loss.detach());loss_sum+=value
                pending.append(dict(support_index=indices[j],loss=value,gradient_norm=None,
                    gradient_rms=None,gradient_not_measured='one mean backward per chunk',diagnostics=diagnostics))
            block_loss=torch.stack([item[0] for item in losses]).mean()
            backwards+=1
            g=torch.autograd.grad(block_loss,weight)[0].detach()
            if not torch.isfinite(g).all() or not torch.isfinite(g.norm()):raise FloatingPointError('Nonfinite support gradient')
            equivalent+=len(indices);total.add_(g,alpha=len(indices)/count)
            elapsed=time.monotonic()-begin
            for item in pending:item.update(seconds_amortized=elapsed/len(indices),backward_completed=True)
            records.extend(pending)
            del losses,loss,block_loss,g,pending
        assert weight._version==before,'W changed during gradient accumulation'
        if not torch.isfinite(total).all() or not torch.isfinite(total.norm()):raise FloatingPointError('Nonfinite aggregate gradient')
        return total,dict(loss=loss_sum/count,per_support=records,support_forward_views=forwards,
            autograd_calls=backwards,support_sampler_backward_calls=backwards,
            support_equivalent_backward_views=equivalent,chunk_count=math.ceil(count/chunk_size),
            seconds=time.monotonic()-start,gradient_aggregation='sum(chunkN/N * chunk_mean_gradient) at unchanged W')
    except Exception as exc:
        if not isinstance(exc,(RuntimeError,ValueError,FloatingPointError)):raise
        raise GradientFailure(f'{type(exc).__name__}: {exc}',dict(per_support=records,
            support_forward_views=forwards,autograd_calls=backwards,support_sampler_backward_calls=backwards,
            support_equivalent_backward_views=equivalent,seconds=time.monotonic()-start)) from exc
class Bundle:
    def __init__(self,args,case):
        self.args=args;self.case=case;self.n=args.supports;self.device=args.device;self.bone=args.backbone
        self.prepared=read(args.prepared_receipt) if args.prepared_receipt else None
        self.receipt_sha=sha(args.prepared_receipt) if args.prepared_receipt else None
        started=time.monotonic()
        if self.bone=='duomo':self._duomo()
        else:self._genmo()
        self.available=len(self.ep.support) if self.bone=='duomo' else len(self.ep['supports'])
        if self.prepared:
            assert int(self.prepared['available_supports'])==self.available
            assert self.prepared.get('backbone',self.bone)==self.bone
        self.selected=list(range(self.n)) if self.available>=self.n else []
        self.failure=None if self.selected else f'Insufficient reliable support views: {self.available} < {self.n}'
        self.failure_kind=None if self.selected else 'support_unavailable'
        self.a.basis=self.a.basis.detach();self.basis_sha=tree_sha(self.a.basis);self.basis_version=self.a.basis._version
        self.baseline=HORIZON/'predictions'/self.bone/case['name']/'k00.npz'
        base=read(self.baseline.with_suffix('.json'));assert base['complete'] and base['labels_read_online'] is False
        assert sha(self.baseline)==base['prediction_sha256']
        previous=read(self.baseline.parent/'binding.json');assert previous['case']['id']==case['id']
        assert previous['checkpoint'].get('sha256',previous['checkpoint'].get('sha'))==self.checkpoint.get('sha256',self.checkpoint.get('sha'))
        with np.load(self.baseline,allow_pickle=False) as z:self.root=z['root_world'].copy()
        self.initialization_seconds=time.monotonic()-started+getattr(args,'preloaded_init_seconds',0.)
    def _duomo(self):
        import export_demo_duomo as demo
        self.demo=demo;os.environ['MOTIONTTT_POSE_RUN']=self.case.get('run_id',demo.RUN_ID)
        from motionttt.pose_recovery import runtime as rt
        from motionttt.ttt.inputs import load_inputs
        from motionttt.backbones.body_export import BodyExporter
        plan,migration=demo.demo_gate(rt);row,obs,original=demo.input_row(self.case,rt.OUT)
        cp=Path(self.case.get('checkpoint',rt.OUT/'training/similarity_historical_seed11_n1024/final.pt'))
        rec=read(cp.with_name('receipt.json'));assert rec['complete'] and rec['optimizer_updates']==1024 and sha(cp)==rec['checkpoint_sha256']
        torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
        state=torch.load(cp,map_location=self.device,weights_only=True)
        self.config=copy.deepcopy(state['config']);assert self.config['seed']==11 and self.config['inner_steps']==3 and self.config['loss_mode']=='similarity' and self.config['inner_clip'] is None
        self.checkpoint=dict(path=str(cp),sha256=sha(cp))
        input_begin=time.monotonic();old_ep,old_cache=load_inputs(row,'cpu' if self.prepared else self.device)
        if self.prepared:
            self.ep,self.cache=load_inputs(self.prepared,self.device)
            for key in ['final_task','targets','H','O','V']:assert tree_sha(getattr(self.ep,key))==tree_sha(getattr(old_ep,key)),key
            assert tree_sha(self.cache['final'])==tree_sha(old_cache['final'])
            for i in range(2):
                assert tree_sha(self.ep.support[i])==tree_sha(old_ep.support[i])
                assert tree_sha(self.cache[f'support_{i}'])==tree_sha(old_cache[f'support_{i}'])
        else:self.ep,self.cache=old_ep,old_cache
        self.input_load_seconds=time.monotonic()-input_begin
        assert self.ep.labels is None
        self.a=demo.make_adapter(rt,plan);self.a.basis=state['basis'].detach().to(self.device)
        self.sources=dict(rt.source_files());self.sources['scripts/export_demo_duomo.py']=sha(demo.__file__)
        self.input_binding=dict(original=original,observations_sha256=sha(obs),prepared_sha256=self.receipt_sha,
            final_cache_sha256=tree_sha(self.cache['final']),original_2_bitwise_preserved=True,source_compatibility=migration)
        self.model_versions=[(p,p._version) for m in (self.a.provider.model.cs_model,self.a.provider.model.ws_model) for p in m.parameters()]
        assert not any(p.requires_grad for p,_ in self.model_versions)
        self.exporter_factory=BodyExporter;self.exporter=None;rt.strict_precision()
    def _genmo(self):
        import export_demo_genmo as demo
        import gem_meta_formal as formal
        from motionttt.experiments.gem import runtime as rt
        from motionttt.ttt.episodic import restrict_recovery_observations
        self.demo=demo;self.formal=formal;rt.precision();self.a,self.config,self.checkpoint=self.args.preloaded_genmo
        assert self.a.visible_weight==1. and self.a.steps==50 and self.config['inner_lr']==.03 and self.config['inner_clip'] is None
        input_begin=time.monotonic();old_ep,old_rec,info,_=demo.load_case(self.case);assert old_ep is not None
        if self.prepared:
            assert sha(self.prepared['episode'])==self.prepared['episode_sha256']
            ep=torch.load(self.prepared['episode'],map_location='cpu',weights_only=True);assert ep['contains_labels'] is False
            self.ep=restrict_recovery_observations(ep)
            for key in ['final','target_uv','target_confidence','image_size','frame_ids','timestamps','reliable_visible']:
                assert tree_sha(self.ep[key])==tree_sha(old_ep[key]),key
            for i in range(2):
                for key in ['role','target_mask','anchors']:assert tree_sha(self.ep['supports'][i][key])==tree_sha(old_ep['supports'][i][key]),key
        else:self.ep=old_ep
        self.input_load_seconds=time.monotonic()-input_begin
        self.info=info;self.sources=dict(formal.sources());self.sources['scripts/export_demo_genmo.py']=sha(demo.__file__)
        self.input_binding=dict(original_receipt_sha256=info['input_receipt_sha256'],original_episode_sha256=old_rec['episode_sha256'],
            prepared_sha256=self.receipt_sha,final_role_sha256=tree_sha(self.ep['final']),original_2_bitwise_preserved=True)
        self.frozen=formal.frozen_state(self.a)
    def prefix(self,n):
        return dataclasses.replace(self.ep,support=self.ep.support[:n]) if self.bone=='duomo' else dict(self.ep,supports=self.ep['supports'][:n])
    def chunk_losses(self,weight,indices):
        if self.bone=='genmo':
            result=[]
            for i in indices:
                loss,details=self.a.support_loss(dict(self.ep,supports=[self.ep['supports'][i]]),weight,self.config['loss_mode'])
                result.append((loss,details[0]))
            return result
        from motionttt.ttt.sampling import sample_support,decode_fixed_root
        from motionttt.ttt.geometry import recovery_residual
        caches=[self.cache[f'support_{i}'] for i in indices];samples=sample_support(self.a,caches,weight);result=[]
        for i,cache,sample in zip(indices,caches,samples):
            s=self.ep.support[i];pred=decode_fixed_root(self.a,cache,sample)
            loss,details=recovery_residual(pred,self.ep.targets,s.task.context.allowed,s.target_mask,self.config['loss_mode'])
            result.append((loss,details))
        return result
    def original_loss(self,weight,n):
        if self.bone=='genmo':return self.a.support_loss(self.prefix(n),weight,self.config['loss_mode'])[0]
        from motionttt.ttt.geometry import recovery_loss
        return recovery_loss(self.a,self.cache,self.prefix(n),weight,self.config['loss_mode'],2)[0]
    def coverage(self):
        masks=[];anchors=[];per=[]
        for i in self.selected:
            if self.bone=='duomo':s=self.ep.support[i];m=s.target_mask.detach().cpu();a=s.task.context.allowed.detach().cpu()
            else:s=self.ep['supports'][i];m=s['target_mask'];a=s['anchors']
            masks.append(m);anchors.append(a);per.append(dict(support_index=i,target_count=int(m.sum()),anchor_count=int(a.sum())))
        return dict(per_support=per,unique_target_count=int(torch.stack(masks).any(0).sum()) if masks else 0,
            summed_target_count=sum(p['target_count'] for p in per),unique_anchor_count=int(torch.stack(anchors).any(0).sum()) if anchors else 0,
            counts_are_observation_targets_not_3D_labels=True)
    def check_frozen(self):
        assert tree_sha(self.a.basis)==self.basis_sha and self.a.basis._version==self.basis_version and not self.a.basis.requires_grad
        if self.bone=='duomo':assert all(p._version==v and not p.requires_grad for p,v in self.model_versions)
        else:self.formal.frozen_check(self.a,self.frozen)
    def export(self,weight,k,out,binding):
        if self.bone=='genmo':self.demo.export_prediction(self.a,self.ep,weight,k,out,binding,self.root)
        else:
            if self.exporter is None:
                with preserve_rng():self.exporter=self.exporter_factory(self.a.provider.upstream_root,out/'conversion_runtime',self.device)
            with torch.no_grad():prediction,_=self.a.generate(self.cache['final'],weight)
            if not torch.isfinite(prediction.mesh_world).all():raise FloatingPointError('Nonfinite generated body')
            assert np.array_equal(prediction.root_world.detach().cpu().numpy(),self.root),'Frozen root changed'
            self.demo.generate_mesh(self.exporter,prediction,self.ep.targets,out,k)
        with np.load(out/f'k{k:02d}.npz',allow_pickle=False) as z:assert np.array_equal(z['root_world'],self.root),'Export root changed'
def share_npz(source,dest,expected):
    assert sha(source)==expected
    if dest.exists():assert sha(dest)==expected;return
    tmp=dest.with_name(dest.name+'.partial')
    try:os.link(source,tmp)
    except OSError:shutil=__import__('shutil');shutil.copyfile(source,tmp)
    assert sha(tmp)==expected;tmp.replace(dest)
def zero_preflight(bundle,weight,out,binding):
    folder=out/'zero_forward';folder.mkdir(parents=True,exist_ok=True)
    with preserve_rng():bundle.export(weight,0,folder,binding)
    comparisons={}
    with np.load(folder/'k00.npz',allow_pickle=False) as new,np.load(bundle.baseline,allow_pickle=False) as old:
        for key in ['root_world','vertices_world','frame_ids','timestamps']:
            assert key in new and key in old
            left,right=new[key],old[key];assert left.shape==right.shape
            comparisons[key]=dict(exact=np.array_equal(left,right),max_abs=float(np.abs(left-right).max()),
                rms=float(np.square(left.astype(np.float64)-right).mean()**.5))
    passed=all(comparisons[k]['exact'] for k in ['root_world','frame_ids','timestamps']) and comparisons['vertices_world']['max_abs']<=1e-5
    record=dict(complete=True,passed=passed,actual_forward=True,not_a_hardlink=True,
        binding_sha256=digest(binding),reference_sha256=sha(bundle.baseline),prediction_sha256=sha(folder/'k00.npz'),
        comparisons=comparisons,tolerance_vertices_max_abs_m=1e-5,labels_read_online=False)
    write(out/'zero_preflight.json',record);assert passed,'Actual W0 forward differs from retained K0'
def gradient_preflight(bundle,weight,out,binding):
    assert bundle.available>=bundle.n
    original=io.rng_state()
    try:
        with preserve_rng():
            if bundle.n==2:
                loss=bundle.original_loss(weight,2);ref=torch.autograd.grad(loss,weight)[0].detach();ref_loss=float(loss.detach());del loss
            else:
                ref,detail=accumulated_gradient(weight,bundle.n,1,bundle.chunk_losses);ref_loss=detail['loss']
        records={}
        for chunk in [1,2]:
            with preserve_rng():g,details=accumulated_gradient(weight,bundle.n,chunk,bundle.chunk_losses)
            records[str(chunk)]=dict(relative_l2=float((g-ref).norm()/ref.norm().clamp_min(1e-12)),
                max_abs=float((g-ref).abs().max()),loss=details['loss'],loss_abs_difference=abs(details['loss']-ref_loss))
            del g
        passed=all(r['relative_l2']<=1e-5 or r['max_abs']<=1e-7 for r in records.values())
        record=dict(complete=True,passed=passed,N=bundle.n,native_original_objective_reference=bundle.n==2,reference_loss=ref_loss,reference_gradient_norm=float(ref.norm()),
            comparisons=records,binding_sha256=digest(binding),threshold=dict(relative_l2=1e-5,or_absolute_max=1e-7),
            gradient_mean_not_sum=True,chunk_graphs_released=True)
        write(out/'gradient_preflight.json',record);assert passed,'Gradient accumulation differs from original mean objective'
    finally:io.restore_rng(original)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backbone',choices=['duomo','genmo'],required=True);p.add_argument('--case-json',type=Path,required=True)
    p.add_argument('--prepared-receipt',type=Path);p.add_argument('--use-original-inputs',action='store_true')
    p.add_argument('--supports','--support-count',dest='supports',type=int,choices=COUNTS,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--chunk-size',type=int,default=2)
    p.add_argument('--target-k',type=int);p.add_argument('--check-gradients',action='store_true')
    args=p.parse_args()
    # Native GENMO initialization changes cwd to its upstream checkout.
    args.case_json=args.case_json.resolve();args.output=args.output.resolve()
    if args.prepared_receipt:args.prepared_receipt=args.prepared_receipt.resolve()
    maximum=max(milestones(args.supports));target=args.target_k if args.target_k is not None else maximum
    assert 0<=target<=maximum and args.chunk_size>=1
    if args.use_original_inputs:assert args.prepared_receipt is None and args.supports<=2
    else:assert args.prepared_receipt is not None and args.prepared_receipt.exists()
    permitted={'GPU-45ccfd92-0ed2-769b-0c26-0aaaa5027a51','GPU-d154c98b-8cc7-c5a0-84ec-8dd739abbdc8','GPU-02bbe6e3-a140-e597-a715-c9d8cc96c6b4','GPU-f7da9b45-c12d-30b7-8e43-b757cad78051'}
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in permitted,'Expose exactly one authorized physical GPU0-3 by UUID'
    assert args.device=='cuda:0';torch.cuda.set_device(0);io.seed_everything(11)
    start=time.monotonic();case=read(args.case_json);out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # Formal load verifies training provenance SHA, including label artifact bytes.
    # This fixed checkpoint verification precedes the deployment phase. No GT is
    # decoded or passed to the online Bundle, supports, losses, or predictions.
    if args.backbone=='genmo':
        from motionttt.experiments.gem import runtime as grt
        import gem_meta_formal as formal
        before_load=time.monotonic();grt.precision()
        args.preloaded_genmo=formal.load_for_evaluation(11)
        args.preloaded_init_seconds=time.monotonic()-before_load
    from motionttt.experiments.gem.inference import forbid_labels
    import export_demo_duomo as dd
    with forbid_labels(),dd.no_labels():
        bundle=Bundle(args,case);coverage=bundle.coverage()
        cfg=dict(bundle.config,requested_supports=args.supports,support_count=args.supports,
            available_supports=bundle.available,selected_support_indices=bundle.selected,training_inner_steps=3,
            study_max_k=maximum,study_milestones=milestones(args.supports),chunk_size=args.chunk_size,
            gradient_aggregation='same-W chunk-count weighted mean; one SGD after all N',new_clipping=False)
        sources=dict(bundle.sources)
        for f in ['ttt_support_infer.py','ttt_horizon_common.py']:sources['scripts/'+f]=sha(ROOT/'scripts'/f)
        binding=io.make_binding(args.backbone,case,cfg,bundle.checkpoint,bundle.input_binding,sources)
        binding.update(schema='ttt_support_count_v1',save_every=1,max_k=maximum,trajectory='continuous W0 per N; fixed ordered support prefix; same-W chunk mean then one SGD')
        baseline_sha=sha(bundle.baseline)
        weight,step,trace,failure=io.initialize_or_restore(out,binding,bundle.a.initial_weight(),args.device)
        assert step<=target,'Requested target precedes saved state'
        failure=failure or bundle.failure
        failure_kind=bundle.failure_kind if bundle.failure else ('numerical_or_observation' if failure else None)
        def save():
            io.save_progress(out,binding,weight,step,trace,failure,checkpoint=True)
            path=out/'fast_weights'/f'W_step{step:04d}.pt';side=path.with_suffix('.json')
            record=dict(complete=True,step=step,actual_updates=actual(trace),sha256=sha(path),binding_sha256=digest(binding),rng_saved=True)
            if side.exists():assert read(side)==record
            else:write(side,record)
        if not (out/'latest.json').exists():save()
        def predict(k):
            side=out/f'k{k:02d}.json';dest=side.with_suffix('.npz')
            if side.exists():
                r=read(side);assert r['binding_sha256']==digest(binding) and sha(dest)==r['prediction_sha256'];return float(r.get('seconds') or 0.)
            begin=time.monotonic();unavailable=failure_kind=='support_unavailable' and k>0
            if k==0 or failure:share_npz(bundle.baseline if k==0 else out/'k00.npz',dest,baseline_sha)
            else:bundle.export(weight,k,out,binding)
            status='ready' if k==0 or not failure else ('unavailable' if unavailable else 'fallback')
            r=io.prediction_record(out,binding,k,True,status=status,failure=failure if k else None,actual_updates=actual(trace) if k else 0,seconds=time.monotonic()-begin)
            r.update(schema='ttt_support_count_prediction_v1',requested_supports=args.supports,available_supports=bundle.available,
                selected_support_indices=bundle.selected,metric_eligible=not unavailable,
                support_sampler_backward_calls=sum(int(t.get('support_sampler_backward_calls',0)) for t in trace),
                support_forward_views=sum(int(t.get('support_forward_views',0)) for t in trace),
                autograd_calls=sum(int(t.get('autograd_calls',0)) for t in trace),
                support_equivalent_backward_views=sum(int(t.get('support_equivalent_backward_views',0)) for t in trace),
                peak_memory_gib=torch.cuda.max_memory_allocated()/1024**3,
                failure_kind=failure_kind if k else None)
            write(side,r);return float(r.get('seconds') or 0.)
        predict(0)
        if args.check_gradients and step==0:
            zero_preflight(bundle,weight,out,binding);gradient_preflight(bundle,weight,out,binding)
        if step in milestones(args.supports) and step:predict(step)
        torch.cuda.reset_peak_memory_stats()
        for current in range(step+1,target+1):
            if failure is None:
                try:
                    grad,details=accumulated_gradient(weight,args.supports,args.chunk_size,bundle.chunk_losses)
                    candidate=(weight-bundle.config['inner_lr']*grad).detach()
                    if not torch.isfinite(candidate).all():raise GradientFailure('Nonfinite updated W',details)
                    weight=candidate.requires_grad_(True)
                    trace.append(dict(step=current,successful_update=True,optimizer_updated=True,gradient_norm=float(grad.norm()),
                        weight_norm=float(weight.detach().norm()),weight_rms=float(weight.detach().square().mean().sqrt()),
                        labels_read_online=False,**details));del grad,candidate
                except GradientFailure as exc:
                    if isinstance(exc.__cause__,RuntimeError) and not isinstance(exc.__cause__,torch.cuda.OutOfMemoryError):raise
                    failure=str(exc);failure_kind='numerical_or_observation'
                    trace.append(dict(step=current,successful_update=False,optimizer_updated=False,failure=failure,
                        weight_norm=float(weight.detach().norm()),weight_rms=float(weight.detach().square().mean().sqrt()),
                        labels_read_online=False,**exc.details))
                    exc.__traceback__=None;gc.collect();torch.cuda.empty_cache()
            elif not trace:
                trace.append(dict(step=current,successful_update=False,optimizer_updated=False,failure=failure,failure_kind=failure_kind,
                    seconds=0.,support_sampler_backward_calls=0,support_forward_views=0,per_support=[],labels_read_online=False))
            step=current
            if step in milestones(args.supports):
                try:predict(step)
                except (ValueError,FloatingPointError,torch.cuda.OutOfMemoryError) as exc:
                    failure=f'{type(exc).__name__}: {exc}';failure_kind='prediction_failure'
                    dest=out/f'k{step:02d}.npz';side=dest.with_suffix('.json')
                    if side.exists():raise RuntimeError('Export failed after a sidecar; preserve and inspect') from exc
                    dest.unlink(missing_ok=True);predict(step)
            save();print('SUPPORT_UPDATE',args.backbone,case['name'],'N',args.supports,'K',step,'actual',actual(trace),'failure',failure,flush=True)
        bundle.check_frozen()
        predictions={str(k):read(out/f'k{k:02d}.json') for k in milestones(args.supports) if k<=target}
        record=dict(complete=True,target_k=target,step=step,actual_updates=actual(trace),failure=failure,
            status='input_unavailable' if failure_kind=='support_unavailable' else 'failed_with_fallback' if failure else 'ready',
            binding_sha256=digest(binding),predictions=predictions,labels_read_online=False,root_exact=True,
            extra=dict(requested_supports=args.supports,support_count_requested=args.supports,available_supports=bundle.available,
                support_count_available=bundle.available,selected_support_indices=bundle.selected,coverage=coverage,
                failure_kind=failure_kind,metric_eligible=failure_kind!='support_unavailable',
                support_sampler_backward_calls=sum(int(r.get('support_sampler_backward_calls',0)) for r in trace),
                support_forward_views=sum(int(r.get('support_forward_views',0)) for r in trace),
                autograd_calls=sum(int(r.get('autograd_calls',0)) for r in trace),
                support_equivalent_backward_views=sum(int(r.get('support_equivalent_backward_views',0)) for r in trace),
                backward_count_definition='support_sampler_backward_calls aliases autograd_calls; equivalent views counted separately',
                nominal_successful_support_calls=args.supports*actual(trace),initialization_seconds=bundle.initialization_seconds,
                input_prepare_seconds=bundle.input_load_seconds,input_prepare_reused=True,
                input_prepare_definition='this worker cache read and exact input identity checks; no front-end rerun',
                shared_preparation_seconds=bundle.prepared.get('preparation_seconds',bundle.prepared.get('total_seconds')) if bundle.prepared else None,
                shared_preparation_definition='one shared expanded8 bank; not charged independently per N',
                checkpoint_provenance_checked_before_online_label_gate=True,
                training_provenance_manifest_hashed_before_online_gate=args.backbone=='genmo',
                GT_arrays_loaded=False,online_label_gate_scope=['inputs','support_loss','generation'],
                adaptation_seconds=sum(float(r.get('seconds',0.)) for r in trace),
                prediction_seconds=sum(float(r.get('seconds') or 0.) for r in predictions.values()),
                end_to_end_seconds=time.monotonic()-start,peak_memory_gib=torch.cuda.max_memory_allocated()/1024**3,
                basis_sha256=bundle.basis_sha,basis_frozen=True,backbone_frozen=True,root_frozen=True,
                baseline_hardlink_source=str(bundle.baseline),baseline_sha256=baseline_sha))
        write(out/'online_receipt.json',record);bundle.a.close()
        print('SUPPORT_COMPLETE',args.backbone,case['name'],args.supports,target,flush=True)
if __name__=='__main__':main()

