'Typed no-prediction failure audit, extending immutable v3 without rewriting artifacts.'
from __future__ import annotations
import argparse,ast,collections,copy,json,sys,tempfile,time,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import paper_eval_audit_v3 as v3
import paper_eval_audit_v2 as base
import ttt_horizon_common as io
SOURCE=Path(__file__).resolve();OUT=base.OUT
MISSING_REASONS={'Failure record evaluator differs','Failure record case checksum differs'}

def archived_family(run,checker):
    migration=run/'preflight/score_watch_v2_migration/migration.json';proof=checker.read(migration)
    assert proof['passed'] is True and proof['numerical_core_unchanged'] is True
    result=[]
    for name,key in [('scripts/paper_eval_score_watch.py','old_watcher_sha256'),('scripts/paper_eval_score_watch_v2.py','new_watcher_sha256')]:
        expected=proof[key];current=ROOT/name;archive=run/'source_versions'/(expected+'.py')
        if not archive.exists():
            assert checker.checksum(current)==expected,'Failure writer source is not available at its declared version'
            archive.parent.mkdir(parents=True,exist_ok=True);archive.write_bytes(current.read_bytes())
        assert checker.checksum(archive)==expected,'Failure writer archive checksum differs'
        checker.dependency(archive,expected,str(SOURCE),'typed_failure_writer_source_archive')
        result.append(dict(path=str(archive),sha256=expected,original_path=name))
    checker.dependency(migration,checker.checksum(migration),str(SOURCE),'failure_writer_version_migration')
    return result,dict(path=str(migration),sha256=checker.checksum(migration))

def replay_failure_source(archive,receipt,case,item,step):
    'Execute only the archived deterministic JSON writer AST, with captured write and no evaluator.'
    node=next(n for n in ast.parse(Path(archive['path']).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='score_one')
    captured=[];allowed=Path(item['case_json']).resolve()
    def read_case(path):
        assert Path(path).resolve()==allowed,'Failure replay attempted an unrelated read'
        return copy.deepcopy(case)
    def forbidden(*a,**kw):raise AssertionError('A no-prediction failure must never execute an evaluator')
    with tempfile.TemporaryDirectory(prefix='paper-failure-replay-') as temporary:
        dest=Path(temporary)/'not_created.json'
        def capture(path,value):
            assert Path(path)==dest and not dest.exists()
            captured.append(copy.deepcopy(value))
        env=dict(Path=Path,read=read_case,write=capture,sha=forbidden,ROOT=ROOT,
                 score_file=forbidden,legacy=types.SimpleNamespace(score_one=forbidden))
        exec(compile(ast.Module(body=[node],type_ignores=[]),archive['path'],'exec'),env)
        spec=dict(item,output=str(dest));result=env['score_one']((copy.deepcopy(receipt),str(allowed),step,spec))
        assert result==str(dest) and len(captured)==1 and not dest.exists()
        return captured[0]

def extra_sampling_variant_proof(item,binding,case,checker):
    'Exact fresh declaration/native-producer tag discrepancy, never an inference-setting alias.'
    cfg=binding['config'];expected=item.get('config',{})
    assert item.get('panel')=='prospective_new_sources' and case.get('panel')=='prospective_new_sources'
    assert cfg.get('id')==expected.get('id')=='extra_sampling100'
    assert cfg.get('method')==expected.get('method')=='extra_sampling'
    assert expected.get('variant')=='default' and cfg.get('variant')=='extra_sampling100'
    assert int(item.get('step',item.get('K',0)))==0 and cfg['milestones']==expected['milestones']==[0]
    assert cfg['N']==expected['N']==2 and cfg['sampling_steps']==expected['sampling_steps']==100
    assert cfg['train_seed'] is None and expected['train_seed'] is None
    amendment_path=checker.run/'scope_amendment_v2.json';amendment=checker.read(amendment_path)
    declaration=Path(amendment['addition']['path'])
    assert checker.checksum(declaration)==amendment['addition']['sha256']
    matches=[r for r in base.manifest(declaration) if r['backbone']==item['backbone'] and r['case_json']==item['case_json'] and r['config_id']=='extra_sampling100' and int(r['step'])==0]
    assert len(matches)==1 and matches[0]==item,'Variant resolution requires the unmodified sealed fresh endpoint declaration'
    declared_source=checker.run/'source_versions'/(amendment['source_sha256']+'.py')
    assert declared_source.is_file() and checker.checksum(declared_source)==amendment['source_sha256']
    worker=ROOT/'scripts/paper_eval_worker.py'
    assert binding['source_files']['scripts/paper_eval_worker.py']==checker.checksum(worker)
    tree=ast.parse(worker.read_text());factory=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='configs')
    runtime=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Runtime')
    run=next(n for n in runtime.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    normalization=run.body[0];assert isinstance(normalization,ast.Assign) and isinstance(normalization.targets[0],ast.Name) and normalization.targets[0].id=='cfg'
    env=dict(SEEDS=[11,29,47]);exec(compile(ast.Module(body=[factory],type_ignores=[]),str(worker),'exec'),env)
    native=env['configs'](dict(case,backbone=item['backbone']),'sampling');assert len(native)==1
    env.update(cfg=native[0],self=types.SimpleNamespace(bone=item['backbone']))
    exec(compile(ast.Module(body=[normalization],type_ignores=[]),str(worker),'exec'),env)
    assert env['cfg']==cfg,'Actual sampling config is not the exact frozen native factory and Runtime normalization output'
    assert all(cfg.get(key)==value for key,value in expected.items() if key!='variant')
    for path,h,category in [(amendment_path,checker.checksum(amendment_path),'typed_sampling_scope_amendment'),(declaration,amendment['addition']['sha256'],'typed_sampling_original_declaration'),(declared_source,amendment['source_sha256'],'typed_sampling_declaration_source'),(worker,checker.checksum(worker),'typed_sampling_native_config_source')]:
        checker.dependency(path,h,str(SOURCE),category)
    return dict(schema='fresh_sampling_variant_tag_derivation_v1',declared_variant='default',recorded_variant='extra_sampling100',
        actual_inference_configuration_unchanged=True,all_other_declared_configuration_fields_exact=True,
        native_configs_and_Runtime_normalization_AST_replayed_without_model_or_labels=True,
        declaration_source=dict(path=str(declared_source),sha256=amendment['source_sha256']),native_source=dict(path=str(worker),sha256=checker.checksum(worker)),
        original_declaration_manifest=dict(path=str(declaration),sha256=amendment['addition']['sha256']),no_original_artifact_written=True)

def validate_failure(item,checker,family,score_override=None,case_override=None,binding_override=None,online_override=None,exists_override=None):
    pp=Path(item['prediction']);sp=Path(item['output']);case_path=Path(item['case_json'])
    rp=Path(item.get('online_receipt',pp.parent/'online_receipt.json'));bp=pp.parent/'binding.json'
    score=copy.deepcopy(score_override) if score_override is not None else checker.read(sp)
    case=copy.deepcopy(case_override) if case_override is not None else checker.read(case_path)
    binding=copy.deepcopy(binding_override) if binding_override is not None else checker.read(bp)
    online=copy.deepcopy(online_override) if online_override is not None else checker.read(rp)
    exists=exists_override or (lambda p:Path(p).exists())
    assert score.get('schema')=='paper_metrics_v1' and score.get('status')=='input_unavailable'
    assert 'evaluator_sha256' not in score and 'case_sha256' not in score,'Existing checksums cannot be exempted as missing-only legacy metadata'
    assert score.get('metrics')=={} and not score.get('framewise'),'A non-metric failure cannot contain numeric results'
    assert online.get('complete') is True and online.get('labels_read_online') is False
    assert online.get('status')=='input_unavailable' and online.get('predictions')=={}
    assert binding.get('schema') in ['paper_evaluation_inference_v1','paper_extension_inference_v1']
    assert binding.get('online_labels_allowed') is False
    assert binding.get('case_sha256')==checker.checksum(case_path),'Case content is not its original inference binding'
    assert binding.get('protocol_sha256')==checker.checksum(checker.run/'protocol.json')
    assert binding.get('case')==case['name'] and binding.get('case_id')==case['id']
    assert binding.get('backbone')==item['backbone']==online.get('backbone')==score.get('backbone')
    assert online.get('case')==score.get('case')==case['name']
    if 'binding' in online:assert online['binding']==binding
    assert online.get('binding_sha256',io.digest(online.get('binding',{})))==io.digest(binding)
    cfg=binding['config'];assert cfg==online['config'],'Online and binding configs differ'
    configuration=item.get('config_id',item.get('configuration_id'))
    assert cfg['id']==score.get('configuration_id')==configuration,'Failure configuration differs'
    reference_derivation=[];variant_derivation=None
    for key in ['method','basis_type','train_seed','N','training_budget','sampling_steps','variant','visible_weight','reference_N','reference_K','reference_variant']:
        declared=item.get('config',{}).get(key,item.get(key))
        if key not in item.get('config',{}) and key not in item:continue
        if key=='variant' and cfg.get(key)!=declared:
            variant_derivation=extra_sampling_variant_proof(item,binding,case,checker)
        elif key in cfg or key in item.get('config',{}) or key not in ['reference_N','reference_K','reference_variant']:
            assert cfg.get(key)==declared,('Declared failure config differs',key)
        else:
            # The immutable extension manifest builder explicitly derives comparison metadata defaults.
            plan_path=checker.run/'extensions/task_plan.json';plan=checker.read(plan_path)
            builder=ROOT/'scripts/paper_eval_extension_queue.py'
            assert plan['source_sha256']==checker.checksum(builder)
            tasks=[t for t in plan['tasks'] if t['backbone']==item['backbone'] and t['case']==case['name'] and t['configuration_id']==configuration]
            assert len(tasks)==1
            template=tasks[0]['config_template']
            assert all(cfg.get(k)==value for k,value in template.items()),'Failure config differs from its sealed extension task template'
            default={'reference_N':2,'reference_K':3,'reference_variant':'default'}[key]
            assert declared==template.get(key,default),'Derived endpoint comparison metadata differs from the original manifest builder'
            checker.dependency(plan_path,checker.checksum(plan_path),str(SOURCE),'typed_failure_endpoint_task_plan')
            checker.dependency(builder,plan['source_sha256'],str(SOURCE),'typed_failure_endpoint_manifest_builder')
            reference_derivation.append(dict(field=key,actual_config_field_absent=True,declared_comparison_default=declared,recorded_score_reference=score.get(key),default_from_sealed_builder=default,task_plan_sha256=checker.checksum(plan_path),builder_sha256=plan['source_sha256'],no_actual_inference_parameter_changed=True))
    step=int(item.get('step',item.get('K',0)))
    assert step in cfg['milestones'] and score.get('K')==score.get('step')==step
    input_status=case.get('input_status',{}).get(item['backbone'])
    assert input_status in ['input_failure','frontend_unavailable'],'Only explicit sealed input/frontend failures are accepted'
    assert online.get('failure')==score.get('failure')==input_status,'Failure reason differs from the sealed case and online receipt'
    for k in cfg['milestones']:
        for suffix in ['.npz','.json']:
            assert not exists(pp.parent/(f'k{int(k):02d}'+suffix)),'A no-prediction failure has a prediction or sidecar artifact'
    worker=binding.get('source_files',{}).get('scripts/paper_eval_worker.py')
    assert worker and worker==checker.checksum(ROOT/'scripts/paper_eval_worker.py'),'Failure inference worker source differs'
    matched=[]
    for version in family:
        try:payload=replay_failure_source(version,online,case,item,step)
        except (AssertionError,KeyError,ValueError):continue
        if payload==score:matched.append(version)
    assert matched,'No approved archived failure-writer version reproduces the complete original failure JSON'
    for path,category in [(case_path,'typed_failure_original_case'),(bp,'typed_failure_original_binding'),(rp,'typed_failure_original_online_receipt'),(sp,'typed_failure_original_score')]:
        checker.dependency(path,checker.checksum(path),str(SOURCE),category)
    return dict(typed_schema='legacy_input_unavailable_no_prediction_v1',score=dict(path=str(sp),sha256=checker.checksum(sp)),
        case=dict(path=str(case_path),sha256=checker.checksum(case_path)),binding=dict(path=str(bp),sha256=checker.checksum(bp)),
        online_receipt=dict(path=str(rp),sha256=checker.checksum(rp)),case_name=case['name'],backbone=item['backbone'],configuration_id=configuration,K=step,
        original_status_and_empty_metrics_preserved=True,original_failure_reason=input_status,all_declared_prediction_and_sidecar_artifacts_absent=True,endpoint_comparison_metadata_derivation=reference_derivation,sampling_variant_tag_derivation=variant_derivation,
        matching_archived_source_versions=matched,producer_identity='Verified source-family replay; exact historical process identity is not inferred',
        evaluator_role='No 3D evaluator executed for this failure; evaluator SHA is not applicable, not synthesized',
        case_binding_verified_without_adding_fields=True,no_original_artifact_written=True)

def audit(records,run=OUT,verify_seals=False,verify_provenance=False,output=None,cache=None,rehash=False,limit=None):
    run=Path(run);legacy_output=Path(output).with_name(Path(output).stem+'_unmodified_v3.json') if output else None
    result=v3.audit(records,run,verify_seals,verify_provenance,legacy_output,cache,rehash,limit)
    check=v3.TypedChecker.last;original_errors=copy.deepcopy(result['errors']);family,migration=archived_family(run,check)
    selected=base.manifest(records);selected=selected if limit is None else selected[:limit]
    proofs=[];typed_errors=[];valid_paths=set()
    for item in selected:
        sp=Path(item['output'])
        if not sp.exists():continue
        score=check.read(sp)
        if score.get('status')!='input_unavailable' or 'evaluator_sha256' in score or 'case_sha256' in score:continue
        try:
            proof=validate_failure(item,check,family);proofs.append(proof);valid_paths.add(str(sp))
        except (AssertionError,KeyError,ValueError,FileNotFoundError) as error:
            typed_errors.append(dict(path=str(sp),reason='Typed legacy failure provenance rejected',detail=str(error),error_type=type(error).__name__))
    resolved=[e for e in original_errors if e.get('path') in valid_paths and e.get('reason') in MISSING_REASONS]
    errors=[e for e in original_errors if not(e.get('path') in valid_paths and e.get('reason') in MISSING_REASONS)]+typed_errors
    if verify_provenance:check.verify_dependencies()
    # Retain all original errors; only the explicit inapplicable numeric-score schema requirements are typed-resolved.
    for e in check.provenance_bad:
        if e not in errors:errors.append(e)
    check.save_cache()
    unverified=[r for r in check.historical_sources.values() if r['status']!='verified_versioned_source']
    complete=result['task_complete'] and not errors and not check.missing and not check.directory_refs and not unverified and verify_seals and verify_provenance
    result.update(schema='paper_manifest_audit_v4',source_sha256=base.sha(SOURCE),parent_v3_source_sha256=base.sha(v3.__file__),
        errors=errors,legacy_v3_errors_preserved=original_errors,typed_resolved_v3_schema_requirements=resolved,
        typed_failure_records=proofs,typed_failure_count=len(proofs),typed_failure_rejections=typed_errors,
        failure_writer_source_family=family,failure_writer_migration=migration,
        no_failure_case_or_evaluator_checksums_filled=True,existing_nonempty_or_wrong_checksums_never_exempted=True,
        no_prediction_or_metric_modified=True,complete=complete,acceptance_ready=complete,
        provenance_unique_files=len(check.deps),provenance_verified=sum(x.get('status')=='verified' for x in check.deps.values()),
        unique_hashed_inodes=len(check.unique_hashes),persistent_hash_cache_hits=check.hash_hits,bytes_actually_hashed=check.hash_bytes,
        v4_scope='Strict metadata-schema extension for absent-prediction input failures; all ready-state numerical/seal checks run unchanged through v3',time=time.time())
    if output:
        base.write(output,result)
        base.write(Path(output).with_name(Path(output).stem+'_provenance.json'),dict(files=list(check.deps.values()),historical_source_references=list(check.historical_sources.values()),typed_extension_helpers=result.get('executed_extension_helpers'),typed_failure_writer_source_family=family,source_sha256=base.sha(SOURCE)))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--records',type=Path,required=True);p.add_argument('--output',type=Path,default=OUT/'audit_v4/summary.json')
    p.add_argument('--verify-seals',action='store_true');p.add_argument('--verify-provenance',action='store_true');p.add_argument('--require-complete',action='store_true')
    p.add_argument('--rehash',action='store_true');p.add_argument('--limit',type=int);p.add_argument('--hash-cache',type=Path,default=OUT/'audit_v2/content_sha_cache.json');a=p.parse_args()
    result=audit(a.records,verify_seals=a.verify_seals,verify_provenance=a.verify_provenance,output=a.output,cache=a.hash_cache,rehash=a.rehash,limit=a.limit)
    print(json.dumps({k:result[k] for k in ['expected_states','terminal_states','pending_count','complete','typed_failure_count','provenance_unique_files','provenance_verified','bytes_actually_hashed']}))
    if result['errors']:raise SystemExit(1)
    if a.require_complete and not result['complete']:raise SystemExit(2)
if __name__=='__main__':main()
