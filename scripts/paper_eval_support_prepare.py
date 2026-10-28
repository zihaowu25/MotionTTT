"""Nested N<=4 support preparation with unchanged native first-two tasks.

The two existing project preparation functions are loaded through an audited AST
transformation of the loop bound and explicit reuse of each original DuoMo
support geometry profile. Historical files and protocols are never edited.
All new evidence is physically remasked RGB.
"""
from pathlib import Path
import argparse
import ast
import copy
import fcntl
import hashlib
import json
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
import torch
import ttt_support_prepare as legacy
from motionttt.paths import rebase_dataset_references

RUN=ROOT/'assets/runs/paper_evaluation_20261029_v1'
OLD=ROOT/'assets/runs/ttt_support_count_v1'


def sha(path):return legacy.sha(path)
def read(path):return rebase_dataset_references(json.loads(Path(path).read_text()))
def write(path,value):return legacy.write(path,value)
def precision():
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


def profiled_raster(obs, available, parts, selected_parts, seconds, seed, geometry):
    from motionttt.pose_recovery.preparation import raster
    if len(selected_parts)!=1:raise ValueError('Expected one native selected part')
    return raster(obs, available, parts, selected_parts[0], seconds, seed, geometry)


def audited_functions():
    source=Path(legacy.__file__)
    tree=ast.parse(source.read_text())
    funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['prepare_duomo','prepare_genmo']]
    changes=[]
    class BoundOnly(ast.NodeTransformer):
        def visit_While(self,node):
            for sub in ast.walk(node.test):
                if isinstance(sub,ast.Compare) and isinstance(sub.left,ast.Call) and isinstance(sub.left.func,ast.Name) and sub.left.func.id=='len' and len(sub.ops)==1 and isinstance(sub.ops[0],ast.Lt) and len(sub.comparators)==1 and isinstance(sub.comparators[0],ast.Constant) and sub.comparators[0].value==8:
                    changes.append(dict(line=sub.lineno,before=8,after=4,kind='support_count_loop_bound'))
                    sub.comparators[0].value=4
            return node
    funcs=[BoundOnly().visit(copy.deepcopy(n)) for n in funcs]
    if len(funcs)!=2 or len(changes)!=2:raise ValueError('Legacy support preparation changed; AST audit must be renewed')
    class RecordedGeometry(ast.NodeTransformer):
        def visit_Call(self,node):
            self.generic_visit(node)
            if isinstance(node.func,ast.Name) and node.func.id=='limb_raster':
                if len(node.args)!=6 or node.keywords:raise ValueError('Native raster signature changed')
                node.func.id='profiled_raster'
                node.args.append(ast.parse("metadata['supports'][i%2]['geometry']",mode='eval').body)
                changes.append(dict(line=node.lineno,kind='duomo_extra_support_recorded_geometry',
                    before='historical capsule only',after='cycle unchanged original support0/1 geometry and duration'))
            return node
        def visit_Constant(self,node):
            if node.value=='same historical single-limb PCA capsules':
                changes.append(dict(line=node.lineno,kind='policy_description',
                    before=node.value,after='cycle recorded original support0/1 geometry profiles'))
                node.value='cycle recorded original support0/1 geometry profiles'
            return node
    funcs=[RecordedGeometry().visit(n) if n.name=='prepare_duomo' else n for n in funcs]
    if len(changes)!=4:raise ValueError('Unexpected recorded-geometry transformation count')
    ns=dict(vars(legacy));ns['profiled_raster']=profiled_raster
    module=ast.fix_missing_locations(ast.Module(body=funcs,type_ignores=[]))
    exec(compile(module,str(Path(__file__))+'[audited_native_functions]','exec'),ns)
    return {k:ns[k] for k in ['prepare_duomo','prepare_genmo']},dict(legacy_source=dict(path=str(source),sha256=sha(source)),
        transformed_function_sha256=hashlib.sha256(ast.dump(module,include_attributes=False).encode()).hexdigest(),
        transformations=changes,all_other_function_logic_unchanged=True,
        native_geometry_source=dict(path=str(ROOT/'motionttt/pose_recovery/preparation.py'),sha256=sha(ROOT/'motionttt/pose_recovery/preparation.py')))


class PersistentGEM:
    """Retain immutable native models across preparation cases in one process."""
    def __init__(self):self.instances={};self.originals={};self.real_closes={}
    def __enter__(self):
        import motionttt.backbones.gem.adapter as am
        import motionttt.backbones.gem.conditioning as cm
        self.originals={'adapter':am.GEMAdapter,'frontend':cm.GEMFrontend}
        def factory(kind):
            def get(*args,**kwargs):
                key=(kind,repr(args),repr(sorted(kwargs.items())))
                if key not in self.instances:
                    obj=self.originals[kind](*args,**kwargs)
                    if hasattr(obj,'close'):
                        self.real_closes[key]=obj.close
                        obj.close=lambda:None
                    self.instances[key]=obj
                precision()
                return self.instances[key]
            return get
        am.GEMAdapter=factory('adapter');cm.GEMFrontend=factory('frontend')
        return self
    def __exit__(self,*args):
        import motionttt.backbones.gem.adapter as am
        import motionttt.backbones.gem.conditioning as cm
        am.GEMAdapter=self.originals['adapter'];cm.GEMFrontend=self.originals['frontend']
        for close in self.real_closes.values():close()
        self.instances.clear()


class PersistentDuoMo:
    """Reuse frozen native providers while every temporary adapter closes its hook."""
    def __init__(self):self.instances={};self.originals={}
    def __enter__(self):
        import motionttt.workflow as workflow
        for name in ['provider_from_config','extractor_from_config']:
            self.originals[name]=getattr(workflow,name)
            def get(*args,_name=name,**kwargs):
                key=(_name,repr(args),repr(sorted(kwargs.items())))
                if key not in self.instances:
                    obj=self.originals[_name](*args,**kwargs)
                    if _name=='extractor_from_config' and hasattr(getattr(obj,'plugin',None),'_load_models'):
                        obj.plugin._load_models()
                    if _name=='provider_from_config':
                        native=obj.reconstruct
                        def reconstruct(*a,**k):
                            precision()
                            return native(*a,**k)
                        obj.reconstruct=reconstruct
                    self.instances[key]=obj
                precision()
                return self.instances[key]
            setattr(workflow,name,get)
        return self
    def __exit__(self,*args):
        import motionttt.workflow as workflow
        for name,function in self.originals.items():setattr(workflow,name,function)
        self.instances.clear()


def original_count(case,backbone):
    b=case['bindings'].get(backbone,{})
    if 'episode' in b:
        ep=torch.load(b['episode']['path'],map_location='cpu',weights_only=True)
        return len(ep['supports'])
    if 'bank' not in b:return 0
    from motionttt.data.episode_bank import load_episode_bank
    ep,_=load_episode_bank(b['bank']['path'],'cpu')
    return len(ep.support)


def reuse_index(backbone):
    result={}
    for p in (OLD/'prepared'/backbone).glob('*/receipt.json'):
        d=read(p)
        if d.get('complete') and d.get('available_supports',0)>=4:
            result.setdefault(d['id'],(p,d))
    return result


def same_input(a,b,backbone):
    keys=['episode'] if backbone=='genmo' else ['bank','cache']
    return all(a.get(k,{}).get('sha256')==b.get(k,{}).get('sha256') for k in keys)


def copy_mask(source,target):
    source=Path(source);target=Path(target)
    if not target.exists():os.link(source,target)
    if sha(source)!=sha(target):raise ValueError('Existing support mask link differs')


def truncate_old(case,backbone,folder,path,old):
    from motionttt.data.episode_bank import load_episode_bank,save_episode_bank,task_state
    if not same_input(old['original2refs'],case['bindings'][backbone],backbone):return None
    prior=old.get('case_descriptor',{}).get('bindings',{})
    if prior.get('observations',{}).get('sha256')!=case['bindings']['observations']['sha256']:return None
    expected=old.get('binding',{}).get('case_sha256')
    # The data tensors themselves, not the historical human-readable name, bind reuse.
    for k in ['bank','cache','episode']:
        if k in old and sha(old[k])!=old[k+'_sha256']:raise ValueError('Old maximum-bank tensor changed')
    stats=[];masks=[]
    for i,s in enumerate(old['supports'][:4]):
        target=folder/f'support_{i}.npz';copy_mask(s['mask_path'],target)
        stats.append(dict(s,mask_path=str(target),mask_sha256=sha(target)))
        masks.append(legacy.load_mask(target))
    if backbone=='genmo':
        ep=torch.load(old['episode'],map_location='cpu',weights_only=True)
        original=torch.load(case['bindings']['genmo']['episode']['path'],map_location='cpu',weights_only=True)
        assert legacy.object_sha(ep['final'])==legacy.object_sha(original['final'])
        assert [legacy.object_sha(s) for s in ep['supports'][:2]]==[legacy.object_sha(s) for s in original['supports']]
        ep['supports']=ep['supports'][:4];target=folder/'episode.pt';legacy.save(target,legacy.cpu_tree(ep))
        tensors=dict(episode=str(target),episode_sha256=sha(target))
    else:
        import dataclasses
        ep,meta=load_episode_bank(old['bank'],'cpu');native,_=load_episode_bank(case['bindings']['duomo']['bank']['path'],'cpu')
        assert legacy.object_sha(task_state(ep.final_task))==legacy.object_sha(task_state(native.final_task))
        assert [legacy.object_sha(task_state(s.task))+legacy.object_sha(s.target_mask) for s in ep.support[:2]]==[legacy.object_sha(task_state(s.task))+legacy.object_sha(s.target_mask) for s in native.support]
        ep=dataclasses.replace(ep,support=ep.support[:4]).validate()
        target=folder/'episode.pt';save_episode_bank(target,ep,dict(meta,supports=stats,requested_supports=4,reused_maximum_bank_sha256=sha(old['bank'])))
        cached=torch.load(old['cache'],map_location='cpu',weights_only=False)
        cached['caches']={k:v for k,v in cached['caches'].items() if not k.startswith('support_') or int(k.split('_')[-1])<4}
        cached['bank_sha256']=sha(target);cf=folder/'cache.pt';legacy.save(cf,cached)
        tensors=dict(bank=str(target),bank_sha256=sha(target),cache=str(cf),cache_sha256=sha(cf))
    from motionttt.data.clip_dataset import load_observation_bundle
    obs=load_observation_bundle(case['bindings']['observations']['path']);raw,_=legacy.input_rgb(case,obs)
    D=legacy.load_mask(case['bindings']['deployment_mask']['path']) if case['dataset']=='bedlam' else np.zeros(raw.shape[:3],bool)
    return dict(**tensors,supports=stats,failures=old.get('failures',[]),attempts=0,
                frontend_seconds=0.,preparation_seconds=0.,reused_existing_maximum=True,
                reused_prepared_receipt=dict(path=str(path),sha256=sha(path)),
                original_tensor_fingerprints=old['original_tensor_fingerprints'],
                original_first2_bitwise_verified=True,final_input_bitwise_verified=True,
                root_sha256=old['root_sha256'],native_policy=old['native_policy'],
                _raw=raw,_D=D,_masks=masks,_identity=legacy.frame_identity(case,obs))


def contacts(run,backbone,case,raw,D,masks,stats,identity):
    from PIL import Image,ImageDraw
    from render_motion_demo import fit,font
    cw,ch,head=300,390,90
    image=Image.new('RGB',(4*cw,2*ch+head+60),'white');draw=ImageDraw.Draw(image)
    draw.text((10,8),backbone.upper()+' | '+case['name']+' | nested prefixes N=1/2/4',font=font(20),fill='black')
    draw.text((10,40),'TOP: actual deployment RGB. BOTTOM: original D plus S_i. Frame is labelled per support.',font=font(16),fill='black')
    frames=[]
    for i in range(4):
        x=i*cw
        if i>=len(masks):
            draw.text((x+10,head+30),f'Support{i}: unavailable',font=font(18),fill='red');continue
        active=np.where(masks[i].any((1,2)))[0];t=int(active[len(active)//2])
        frames.append(dict(index=i,local_frame=t,source_frame_id=identity['source_frame_ids'][t]))
        a=raw[t].copy();a[D[t]]=0;b=a.copy();b[masks[i][t]]=0
        for r,array in enumerate([a,b]):
            y=head+r*ch;draw.text((x+6,y+4),f'S{i} | frame {identity["source_frame_ids"][t]}',font=font(16),fill='black')
            image.paste(fit(array,(cw,ch-68),bg=(255,255,255)),(x,y+30))
            draw.text((x+6,y+ch-28),f'targets={stats[i]["target_count"]}; anchors={stats[i]["anchor_count"]}',font=font(14),fill='black')
    draw.text((10,head+2*ch+10),'Original two tasks unchanged; added support conditions recomputed from actually masked RGB. No 3D labels.',font=font(16),fill='black')
    path=run/'input_visual'/backbone/(case['name']+'.jpg');path.parent.mkdir(parents=True,exist_ok=True);image.save(path,quality=94)
    item=dict(path=str(path),sha256=sha(path),case=case['name'],backbone=backbone,frames=frames,
              available_supports=len(masks),approved=False,actual_image_inspection=False)
    write(path.with_suffix('.json'),item)
    return item


def cases_from(args):
    if args.case_json:return [args.case_json]
    d=read(args.case_list)
    items=d.get('cases',d.get('jobs',[])) if isinstance(d,dict) else d
    result=[]
    for x in items:
        if isinstance(x,str):result.append(Path(x))
        elif 'path' in x:result.append(Path(x['path']))
        elif 'case_json' in x:result.append(Path(x['case_json']))
        else:raise ValueError('Case list requires explicit path/case_json for every item')
    return result


def execute(args):
    from contextlib import nullcontext
    from motionttt.experiments.gem.inference import forbid_labels
    args.output_root=args.output_root.resolve()
    torch.set_num_threads(2);torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
    torch.cuda.set_device(torch.device(args.device));precision()
    funcs,audit=audited_functions();old=reuse_index(args.backbone)
    paths=cases_from(args)[args.rank::args.workers]
    if args.limit is not None:paths=paths[:args.limit]
    with (PersistentGEM() if args.backbone=='genmo' else PersistentDuoMo()):
        for path in paths:
            case=read(path);folder=args.output_root/'prepared'/args.backbone/case['name'];folder.mkdir(parents=True,exist_ok=True)
            binding=dict(case_sha256=sha(path),source_sha256=sha(__file__),native_audit=audit,
                         backbone=args.backbone,original2refs=case['bindings'].get(args.backbone,{}),requested_supports=4,
                         selection='Original part/duration/geometry profiles; unchanged first two tasks; native deterministic extra-mask order')
            with (folder/'lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                target=folder/'receipt.json'
                if target.exists():
                    r=read(target)
                    if r['binding']!=binding:raise ValueError('Prepared support binding changed; migrate explicitly')
                    for k in ['episode','bank','cache']:
                        if k in r:assert sha(r[k])==r[k+'_sha256']
                    print('VERIFIED',args.backbone,case['name'],r['available_supports'],flush=True);continue
                begin=time.monotonic()
                with forbid_labels():
                    count=original_count(case,args.backbone)
                    if count!=2:
                        b=case['bindings'].get(args.backbone,{})
                        r={k:b[k]['path'] for k in ['episode','bank','cache'] if k in b}
                        r.update({k+'_sha256':b[k]['sha256'] for k in ['episode','bank','cache'] if k in b})
                        r.update(supports=[],failures=[dict(reason='Native N2 support bank unavailable; nested policy cannot invent a prefix')],
                                 available_supports=count,original_first2_bitwise_verified=None,
                                 final_input_bitwise_verified=bool('episode' in b or 'bank' in b),
                                 status='partial_supports' if ('episode' in b or 'bank' in b) else 'input_failure',input_visual=None)
                    else:
                        r=None
                        if case['id'] in old:r=truncate_old(case,args.backbone,folder,*old[case['id']])
                        if r is None:r=funcs['prepare_'+args.backbone](case,args.output_root,folder,args.device)
                        raw,D,masks,identity=[r.pop(k) for k in ['_raw','_D','_masks','_identity']]
                        r.update(available_supports=len(r['supports']),frame_identity=identity,
                                 input_visual=contacts(args.output_root,args.backbone,case,raw,D,masks,r['supports'],identity))
                        r['status']='ready' if r['available_supports']==4 else 'partial_supports'
                r.update(schema_version='paper_support_prepare_v1',case=case['name'],id=case['id'],backbone=args.backbone,
                         binding=binding,original2refs=case['bindings'].get(args.backbone,{}),case_descriptor=case,
                         original_inputs_reused=True,requested_supports=4,complete=True,labels_read=False,contains_labels=False,
                         support_order=list(range(r['available_supports'])),total_seconds=time.monotonic()-begin,
                         source_sha256=sha(__file__),cost_note='Maximum N4 preparation, shared by all nested support-count comparisons')
                write(target,r);print('PREPARATION_COMPLETE',args.backbone,case['name'],r['available_supports'],round(r['total_seconds'],2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backbone',choices=['duomo','genmo'],required=True)
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--case-json',type=Path);group.add_argument('--case-list',type=Path)
    p.add_argument('--device',default='cuda:0');p.add_argument('--output-root',type=Path,default=RUN/'data/supports')
    p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--limit',type=int)
    execute(p.parse_args())

if __name__=='__main__':main()
