"""Versioned, multi-seed paper inference. Labels are forbidden online."""
import argparse,contextlib,copy,dataclasses,fcntl,gc,json,os,sys,time,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
import torch
import ttt_horizon_common as io
import ttt_support_infer as support
from ttt_horizon_panel import read
OUT=ROOT/'assets/runs/paper_evaluation_20261029_v1'
SEEDS=(11,29,47)

def npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.partial')
    with temp.open('wb') as f:np.savez_compressed(f,**arrays)
    temp.replace(path)

def configs(case,stage='main'):
    curve=case['dataset']=='bedlam' and case.get('panel')=='observed_development'
    points=[0,1,3,5,6,10] if curve else [0,3]
    if stage=='main':
        return [dict(id='fixed_n2_default',basis_type='fixed',train_seed=None,method='fixed',N=2,milestones=points,loss_mode='similarity')]+[
          dict(id=f'meta_s{s}_n2_default',basis_type='meta',train_seed=s,method='meta',N=2,milestones=points,loss_mode='similarity') for s in SEEDS]
    if stage=='ablations':
        rows=[dict(id='fixed_n2_direct',loss_mode='full2d'),dict(id='fixed_n2_translation',loss_mode='translation')]
        if case['backbone']=='genmo':rows.append(dict(id='fixed_n2_visible_off',loss_mode='similarity',visible_weight=0.))
        return [dict(basis_type='fixed',train_seed=None,method='fixed',N=2,milestones=[0,3],**r) for r in rows]
    if stage=='sampling':return [dict(id='extra_sampling100',basis_type='fixed',train_seed=None,method='extra_sampling',N=2,milestones=[0],loss_mode='similarity',sampling_steps=100)]
    raise ValueError(stage)

class Runtime:
    def __init__(self,bone):
        self.bone=bone;self.exporter=None;self.cache={};self.completed={};self.initialization=time.monotonic();self.device='cuda:0'
        torch.cuda.set_device(0);torch.set_num_threads(4);io.seed_everything(11)
        if bone=='duomo':
            os.environ['MOTIONTTT_POSE_RUN']='formal_paper_20261009_v2'
            import export_demo_duomo as dd
            from motionttt.pose_recovery import runtime as rt
            from motionttt.backbones.body_export import BodyExporter
            self.demo=dd;self.rt=rt;self.plan,self.migration=dd.demo_gate(rt)
            self.a=dd.make_adapter(rt,self.plan)
            self.a0=self.a.basis.detach().clone()
            cp=rt.OUT/'training/similarity_historical_seed11_n1024/final.pt'
            torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
            st=torch.load(cp,map_location='cpu',weights_only=True);self.cfg=copy.deepcopy(st['config'])
            with support.preserve_rng():self.exporter=BodyExporter(self.a.provider.upstream_root,OUT/'conversion_runtime'/str(os.getpid()),self.device)
            rt.strict_precision()
            self.frozen=[(p,p._version) for m in [self.a.provider.model.cs_model,self.a.provider.model.ws_model] for p in m.parameters()]
            self.sources=rt.source_files();self.sources['scripts/export_demo_duomo.py']=io.sha(dd.__file__)
        else:
            import gem_meta_formal as formal
            import export_demo_genmo as gd
            from motionttt.experiments.gem import runtime as rt
            self.formal=formal;self.rt=rt;self.demo=gd
            self.a,self.cfg,_=formal.load_for_evaluation(11)
            gen=torch.Generator(device='cpu').manual_seed(20261005)
            self.a0=torch.linalg.qr(torch.randn(1024,96,generator=gen),mode='reduced').Q.cuda()
            self.frozen=formal.frozen_state(self.a);rt.precision()
            self.sources=formal.sources();self.sources['scripts/export_demo_genmo.py']=io.sha(gd.__file__)
        self.sources['scripts/paper_eval_worker.py']=io.sha(__file__)
        self.sources['scripts/ttt_support_infer.py']=io.sha(ROOT/'scripts/ttt_support_infer.py')
        folder=OUT/'source_versions';folder.mkdir(exist_ok=True)
        for rel,h in self.sources.items():
            source=ROOT/rel
            if source.is_file():
                body=source.read_bytes();assert __import__('hashlib').sha256(body).hexdigest()==h
                dest=folder/(h+source.suffix)
                if not dest.exists():dest.write_bytes(body)
        self.initialization=time.monotonic()-self.initialization
    def checkpoint(self,cfg):
        if cfg['basis_type']=='fixed':
            self.a.basis=self.a0.detach()
            return dict(basis_seed=20261005,basis_sha256=support.tree_sha(self.a0),type='fixed_QR')
        seed=int(cfg['train_seed'])
        if self.bone=='duomo':
            p=self.rt.OUT/f'training/similarity_historical_seed{seed}_n1024/final.pt'
            rec=read(p.parent/'receipt.json');assert rec['complete'] and rec['optimizer_updates']==1024
            assert io.sha(p)==rec['checkpoint_sha256']
            st=torch.load(p,map_location='cpu',weights_only=True);assert st['config']['seed']==seed
        else:
            p=ROOT/f'assets/runs/gem_meta_formal_v1/training/seed{seed}/final.pt'
            rec=read(p.with_suffix('.complete.json'));assert rec['updates']==1024 and io.sha(p)==rec['sha256']
            st=torch.load(p,map_location='cpu',weights_only=False);assert st['final'] and st['binding']==self.formal.binding(seed)
        assert torch.isfinite(st['basis']).all();self.a.basis=st['basis'].to(self.device).detach()
        return dict(path=str(p),sha256=io.sha(p),type='meta',updates=1024)
    def set_steps(self,steps):
        if self.bone=='duomo':self.a.provider.steps=steps
        elif self.a.steps!=steps:
            self.a.network.model_cfg.diffusion.test_timestep_respacing=str(steps)
            self.a.network.model_cfg.diffusion.gen_only_test_timestep_respacing=str(steps)
            self.a.network.init_diffusion();self.a.process=self.a.network.test_gen_only_diffusion;self.a.steps=steps
            assert self.a.process.num_timesteps==steps
    def bundle(self,case,cfg):
        b=support.Bundle.__new__(support.Bundle)
        b.args=types.SimpleNamespace(device=self.device);b.case=case;b.bone=self.bone;b.device=self.device
        b.a=self.a;b.config=copy.deepcopy(self.cfg);b.config['loss_mode']=cfg['loss_mode'];b.n=cfg['N']
        if self.bone=='duomo':
            from motionttt.ttt.inputs import load_inputs
            row,obs,original=self.demo.input_row(case,self.rt.OUT)
            b.ep,b.cache=load_inputs(row,self.device);assert b.ep.labels is None
            b.demo=self.demo;b.exporter=self.exporter;b.model_versions=self.frozen
            b.input_binding=dict(original=original,observations_sha256=io.sha(obs),final_cache_sha256=support.tree_sha(b.cache['final']))
            b.available=len(b.ep.support)
        else:
            from motionttt.ttt.episodic import restrict_recovery_observations
            b.ep,rec,info,_=self.demo.load_case(case)
            if b.ep is None:raise ValueError('Input unavailable: '+str(rec.get('reason')))
            b.ep=restrict_recovery_observations(b.ep);b.available=len(b.ep['supports'])
            b.formal=self.formal;b.frozen=self.frozen;b.info=info
            self.a.visible_weight=float(cfg.get('visible_weight',1.))
            b.input_binding=dict(original_receipt_sha256=info['input_receipt_sha256'],episode_sha256=rec['episode_sha256'],final_role_sha256=support.tree_sha(b.ep['final']))
        if cfg.get('prepared_receipt'):
            prep=read(cfg['prepared_receipt']);assert io.sha(cfg['prepared_receipt'])==cfg['prepared_receipt_sha256']
            assert prep.get('original_first2_bitwise_verified') and prep.get('final_input_bitwise_verified')
            if self.bone=='duomo':
                from motionttt.ttt.inputs import load_inputs
                ep,cache=load_inputs(prep,self.device)
                assert ep.labels is None and support.tree_sha(cache['final'])==support.tree_sha(b.cache['final'])
                for i in range(min(2,b.available)):
                    assert support.tree_sha(ep.support[i])==support.tree_sha(b.ep.support[i])
                b.ep,b.cache=ep,cache;b.available=len(ep.support)
            else:
                from motionttt.ttt.episodic import restrict_recovery_observations
                assert io.sha(prep['episode'])==prep['episode_sha256']
                ep=restrict_recovery_observations(torch.load(prep['episode'],map_location='cpu',weights_only=True))
                assert support.tree_sha(ep['final'])==support.tree_sha(b.ep['final'])
                for i in range(min(2,b.available)):assert support.tree_sha(ep['supports'][i])==support.tree_sha(b.ep['supports'][i])
                b.ep=ep;b.available=len(ep['supports'])
            b.input_binding['prepared_receipt_sha256']=cfg['prepared_receipt_sha256']
        b.ep=b.prefix(b.n);b.selected=list(range(min(b.n,b.available)))
        b.failure=None if b.available>=b.n else f'Insufficient reliable support views: {b.available} < {b.n}'
        b.basis_sha=support.tree_sha(self.a.basis);b.basis_version=self.a.basis._version
        return b
    def export(self,b,weight,k,out,binding,root=None):
        begin=time.monotonic()
        if self.bone=='genmo':
            with torch.no_grad():p=self.a.reconstruct(b.ep['final'],weight,full=True)
            vals={x:p[x].detach().cpu().numpy() for x in ['vertices_world','root_world','joints_world']}
            vals.update(faces=np.asarray(self.a.faces),frame_ids=b.ep['frame_ids'].numpy(),timestamps=b.ep['timestamps'].numpy(),
                K=b.ep['final']['K'].numpy(),T_camera_from_world=b.ep['final']['T_camera_from_world'].numpy())
            for key,v in p['parameters'].items():vals['parameter_'+key]=v.detach().cpu().numpy()
            assert all(np.isfinite(v).all() for key,v in vals.items() if np.issubdtype(v.dtype,np.number))
            if root is not None:assert np.array_equal(vals['root_world'],root),'Frozen root changed'
            npz(out/f'k{k:02d}.npz',**vals);return vals['root_world'],time.monotonic()-begin
        with torch.no_grad():p,_=self.a.generate(b.cache['final'],weight)
        if root is not None:assert np.array_equal(p.root_world.detach().cpu().numpy(),root),'Frozen root changed'
        self.demo.generate_mesh(self.exporter,p,b.ep.targets,out,k)
        return p.root_world.detach().cpu().numpy(),time.monotonic()-begin
    def frozen_check(self):
        if self.bone=='genmo':self.formal.frozen_check(self.a,self.frozen)
        else:assert all(not p.requires_grad and p._version==v for p,v in self.frozen)

    def run(self,case,cfg,preflight=False):
        cfg=dict(cfg,visible_weight=cfg.get('visible_weight',0. if self.bone=='duomo' else 1.),variant=cfg.get('variant',cfg['id'].replace('fixed_n2_','') if cfg['basis_type']=='fixed' else 'default'),training_budget=cfg.get('training_budget',1024 if cfg['basis_type']=='meta' else 0),sampling_steps=cfg.get('sampling_steps',50))
        if preflight:cfg=dict(cfg,milestones=[0,1,3])
        out=OUT/('preflight/inference_v2' if preflight else 'predictions')/self.bone/cfg['id']/case['name'];out.mkdir(parents=True,exist_ok=True)
        with (out/'worker.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            start=time.monotonic();checkpoint=self.checkpoint(cfg);self.set_steps(cfg.get('sampling_steps',50))
            from motionttt.experiments.gem.inference import forbid_labels
            import export_demo_duomo as dd
            binding=dict(schema='paper_evaluation_inference_v1',case_sha256=io.sha(case.get('_case_path',OUT/'cases'/f'{case["name"]}.json')),
                case_id=case['id'],case=case['name'],backbone=self.bone,config=cfg,checkpoint=checkpoint,
                protocol_sha256=io.sha(OUT/'protocol.json'),source_files=self.sources,
                basis_sha256=support.tree_sha(self.a.basis),online_labels_allowed=False)
            if (out/'binding.json').exists():assert read(out/'binding.json')==binding,'Resume binding differs'
            else:io.write(out/'binding.json',binding)
            if (out/'online_receipt.json').exists():
                done=read(out/'online_receipt.json')
                assert done.get('binding_sha256',io.digest(done.get('binding',{})))==io.digest(binding),'Completed task binding differs'
                cache_key=str(out)
                if cache_key not in self.completed:
                    for record in done.get('predictions',{}).values():
                        assert io.sha(record['path'])==record['prediction_sha256']
                    self.completed[cache_key]=True
                return done
            if case.get('input_status',{}).get(self.bone) in ['input_failure','frontend_unavailable']:
                result=dict(complete=True,status='input_unavailable',failure=case['input_status'][self.bone],predictions={},binding=binding,case=case['name'],backbone=self.bone,config=cfg,labels_read_online=False)
                io.write(out/'online_receipt.json',result);return result
            try:
                with forbid_labels(),dd.no_labels():b=self.bundle(case,cfg)
            except (ValueError,FileNotFoundError,KeyError) as e:
                result=dict(complete=True,status='input_unavailable',failure=str(e),predictions={},binding=binding,
                    case=case['name'],backbone=self.bone,config=cfg,labels_read_online=False)
                io.write(out/'online_receipt.json',result);return result
            weight=self.a.initial_weight();cursor=0;trace=[];loss_states={};failure=b.failure;root=None
            if (out/'latest.pt').exists():
                st=torch.load(out/'latest.pt',map_location='cpu',weights_only=False);assert st['binding']==binding
                weight=st['weight'].to(self.device).detach().requires_grad_(True);cursor=st['cursor'];trace=st['trace'];loss_states=st['loss_states'];failure=st['failure'];io.restore_rng(st['rng'])
            def save():
                p=out/'latest.pt';tmp=p.with_suffix('.partial')
                torch.save(dict(binding=binding,weight=weight.detach().cpu(),cursor=cursor,trace=trace,loss_states=loss_states,failure=failure,rng=io.rng_state()),tmp);tmp.replace(p)
            def publish(k):
                nonlocal root
                path=out/f'k{k:02d}.npz';side=path.with_suffix('.json')
                if side.exists():
                    old=read(side);assert old['binding_sha256']==io.digest(binding) and io.sha(path)==old['prediction_sha256']
                    with np.load(path,allow_pickle=False) as z:root=z['root_world'].copy()
                    return
                if failure and k:
                    source=out/'k00.npz';support.share_npz(source,path,io.sha(source));seconds=0.
                elif k==0 and cfg['sampling_steps']==50 and not preflight:
                    common=OUT/'frozen'/self.bone/case['name'];common.mkdir(parents=True,exist_ok=True)
                    with (common/'lock').open('a') as handle:
                        fcntl.flock(handle,fcntl.LOCK_EX)
                        ref=common/'k00.npz';seal=ref.with_suffix('.json')
                        if seal.exists():
                            verified=read(seal);assert verified['case_sha256']==binding['case_sha256']
                            assert verified['source_files']==self.sources and io.sha(ref)==verified['prediction_sha256']
                            support.share_npz(ref,path,verified['prediction_sha256'])
                            with np.load(ref,allow_pickle=False) as z:root=z['root_world'].copy()
                            seconds=0.
                        else:
                            with support.preserve_rng(),forbid_labels(),dd.no_labels():root,seconds=self.export(b,None,0,out,binding,root)
                            support.share_npz(path,ref,io.sha(path))
                            io.write(seal,dict(complete=True,case_sha256=binding['case_sha256'],source_files=self.sources,
                                prediction_sha256=io.sha(ref),origin=str(path),zero_basis_invariance_verified_by_preflight=True,labels_read_online=False))
                else:
                    with support.preserve_rng(),forbid_labels(),dd.no_labels():root,seconds=self.export(b,None if k==0 else weight,k,out,binding,root)
                rec=dict(complete=True,status='fallback' if failure and k else 'ready',fallback_reason=failure if k else None,
                    prediction_sha256=io.sha(path),binding_sha256=io.digest(binding),labels_read_online=False,root_exact=True,
                    case=case['name'],id=case['id'],backbone=self.bone,panel=case['panel'],configuration_id=cfg['id'],method=cfg['method'],
                    basis_type=cfg['basis_type'],train_seed=cfg.get('train_seed'),N=cfg['N'],K=k,step=k,
                    visible_weight=cfg['visible_weight'],variant=cfg['variant'],training_budget=cfg['training_budget'],reference_group=cfg.get('reference_group','fixed_n2_visible_off' if self.bone=='genmo' and cfg['visible_weight']==0 else 'fixed_n2_default'),
                    actual_updates=cursor if not failure else sum(bool(t['successful_update']) for t in trace),
                    published_weight_state=0 if failure and k else k,support_available=b.available>=b.n,
                    support_loss=None if failure and k else loss_states.get(str(k)),loss_state=0 if failure and k else k,
                    sampling_steps=cfg.get('sampling_steps',50),seconds=seconds,checkpoint=checkpoint,
                    input_binding=b.input_binding,source_files=self.sources)
                io.write(side,rec)
                p=out/'fast_weights'/f'W{k:02d}.pt';p.parent.mkdir(exist_ok=True)
                torch.save(dict(weight=weight.detach().cpu(),state=k,binding_sha256=io.digest(binding)),p)
            publish(0)
            if preflight and cursor==0 and failure is None:
                g,d=support.accumulated_gradient(weight,b.n,1,b.chunk_losses)
                g2,d2=support.accumulated_gradient(weight,b.n,2,b.chunk_losses)
                relative=float((g-g2).norm()/g.norm().clamp_min(1e-12));maximum=float((g-g2).abs().max())
                native=b.original_loss(weight,b.n);gn=torch.autograd.grad(native,weight)[0]
                native_relative=float((gn-g2).norm()/gn.norm().clamp_min(1e-12));native_max=float((gn-g2).abs().max())
                record=dict(passed=(relative<1e-5 or maximum<1e-7),relative_l2=relative,max_abs=maximum,gradient_norm=float(g.norm()),chunk_losses=[d['loss'],d2['loss']],native_loss=float(native.detach()),native_chunk2_relative_l2=native_relative,native_chunk2_max_abs=native_max,labels_read_online=False)
                io.write(out/'gradient_preflight.json',record)
                assert native_relative<1e-5 or native_max<1e-7,record
                record['native_objective_passed']=True
                record['microchunk1_strict_gradient_passed']=record['passed']
                io.write(out/'gradient_preflight.json',record)
                del g,g2,gn,native
            maximum=max(cfg['milestones'])
            for k in range(cursor,maximum+1):
                cursor=k
                if failure is None and maximum>0:
                    try:
                        if k==maximum:
                            with forbid_labels(),dd.no_labels():last_loss=b.original_loss(weight,b.n)
                            loss_states[str(k)]=float(last_loss.detach());del last_loss
                        else:
                            with forbid_labels(),dd.no_labels():grad,details=support.accumulated_gradient(weight,b.n,2,b.chunk_losses)
                            loss_states[str(k)]=details['loss']
                    except (support.GradientFailure,ValueError,torch.cuda.OutOfMemoryError) as e:
                        failure=f'{type(e).__name__}: {e}';gc.collect();torch.cuda.empty_cache()
                if k in cfg['milestones']:
                    publish(k)
                    side=out/f'k{k:02d}.json';r=read(side)
                    r.update(support_loss=None if failure else loss_states.get(str(k)),loss_state=0 if failure and k else k,
                             requested_loss_state=k,published_weight_state=0 if failure and k else k)
                    io.write(side,r)
                if k==maximum:save();break
                if failure is None:
                    updated=(weight-b.config['inner_lr']*grad).detach()
                    if not torch.isfinite(updated).all():failure='Nonfinite weight update'
                    else:
                        trace.append(dict(step=k+1,loss_state=k,support_loss=details['loss'],successful_update=True,
                            gradient_norm=float(grad.norm()),weight_norm=float(updated.norm()),seconds=details['seconds'],labels_read_online=False))
                        weight=updated.requires_grad_(True)
                    del grad
                cursor=k+1;save()
            if preflight and failure is None:
                with support.preserve_rng(),forbid_labels(),dd.no_labels():
                    ref=self.a.initial_weight()
                    for _ in range(3):
                        loss=b.original_loss(ref,b.n);g=torch.autograd.grad(loss,ref)[0]
                        ref=(ref-b.config['inner_lr']*g).detach().requires_grad_(True);del loss,g
                    difference=float((ref-weight).abs().max());relative=float((ref-weight).norm()/ref.norm().clamp_min(1e-12))
                    assert difference<1e-7 or relative<1e-5
                    zero=out/'zero_check';zero.mkdir(exist_ok=True)
                    self.export(b,self.a.initial_weight(),0,zero,binding,root)
                    with np.load(zero/'k00.npz',allow_pickle=False) as z,np.load(out/'k00.npz',allow_pickle=False) as old:
                        roots=np.array_equal(z['root_world'],old['root_world']);vdiff=float(np.abs(z['vertices_world']-old['vertices_world']).max())
                    assert roots and vdiff<=1e-5
                    io.write(out/'native_preflight.json',dict(passed=True,K3_weight_max_abs=difference,K3_weight_relative_l2=relative,zero_root_exact=roots,zero_vertices_max_abs_m=vdiff,online_label_gate=True,source_sha256=self.sources['scripts/paper_eval_worker.py']))
            self.frozen_check();assert not self.a.basis.requires_grad
            preds={str(k):dict(read(out/f'k{k:02d}.json'),path=str(out/f'k{k:02d}.npz')) for k in cfg['milestones']}
            result=dict(complete=True,status='fallback' if failure else 'ready',failure=failure,predictions=preds,
                config=cfg,binding_sha256=io.digest(binding),case=case['name'],backbone=self.bone,labels_read_online=False,
                frozen_unchanged=True,root_exact=True,trace=trace,loss_states=loss_states,seconds=time.monotonic()-start,
                peak_memory_GiB=torch.cuda.max_memory_allocated()/1024**3)
            io.write(out/'online_receipt.json',result);self.set_steps(50);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--backbone',choices=['duomo','genmo'],required=True)
    p.add_argument('--stage',choices=['main','ablations','sampling'],default='main');p.add_argument('--cases',nargs='*');p.add_argument('--plan',type=Path,default=OUT/'plan.json')
    p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--preflight',action='store_true')
    p.add_argument('--limit',type=int);p.add_argument('--config-limit',type=int);p.add_argument('--queue',action='store_true');args=p.parse_args()
    plan=read(args.plan);records=[r for r in plan['cases'] if not args.cases or r['name'] in args.cases]
    if args.stage!='main':records=[r for r in records if r['dataset']=='bedlam']
    if args.queue:records=sorted(records,key=lambda r:io.digest([args.rank,r['name']]))
    else:records=records[args.rank::args.workers]
    if args.limit:records=records[:args.limit]
    runtime=Runtime(args.backbone)
    try:
        while True:
            busy=0
            for r in records:
                case=read(r['path']);case['backbone']=args.backbone;case['_case_path']=r['path']
                cs=configs(case,args.stage)
                if args.config_limit:cs=cs[:args.config_limit]
                for cfg in cs:
                    try:
                        result=runtime.run(case,cfg,args.preflight)
                        print('PAPER_CASE',args.backbone,case['name'],cfg['id'],result['status'],flush=True)
                    except BlockingIOError:busy+=1;continue
                    except BaseException as e:
                        io.write(OUT/'worker_errors'/f'{args.backbone}_{args.rank}_{case["name"]}_{cfg["id"]}.json',dict(error=repr(e),case=case['name'],config=cfg,backbone=args.backbone))
                        raise
            if not args.queue or not busy:break
            time.sleep(30)
    finally:runtime.a.close()
if __name__=='__main__':main()
