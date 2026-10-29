
"""Explicit final-only W&B publication with a small exact-file whitelist."""
from __future__ import annotations
import argparse,copy,hashlib,json,re,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
from motionttt.evaluation.paper_protocol import read,write,sha
RUN=ROOT/"assets/runs/paper_evaluation_20261029_v1"
DEST=RUN/"wandb_final"
ENTITY="zihao-wu";PROJECT="MotionTTT";RUN_ID="paper-eval-20261029-v1"
MAX_FILE_BYTES=20*1024**2;MAX_TOTAL_BYTES=64*1024**2
CURVES=[f"{b}_{name}" for b in ["genmo","duomo"] for name in ["update_analysis","seed_curves","support_analysis"]]
BASE_FILES=[
 "protocol.json","report/tables_v2/tables.json","report/tables_v2/table_case_metrics.csv",
 "report/tables_v2/table2_common_frame_mask.json","report/tables_v2/aggregation_migration.json",
 "report/tables/display_metadata.json","data/holdout/historical_exposure_audit.json"]
PLOT_FILES=[f"report/plots/{name}.{ext}" for name in CURVES for ext in ["png","pdf"]]
PLOT_DATA=[f"report/plots/{b}_{name}.{ext}" for b in ["genmo","duomo"] for name,ext in [
 ("curve_statistics","json"),("curve_statistics","csv"),("seed_curves","csv"),
 ("support_statistics","json"),("support_statistics","csv")]]
SECRET_PATTERNS=[r"\bhf_[A-Za-z0-9]{20,}\b",r"(?i)WANDB_API_KEY\s*[=:]\s*[\"']?[A-Za-z0-9]{20,}",
 r"(?i)Authorization\s*[=:].{0,30}Bearer\s+[A-Za-z0-9._-]+",r"https?://[^/\s]+:[^/\s]+@"]
SOURCE=Path(__file__).resolve()

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()

def located(root,relative):
    relative=Path(relative)
    if relative.is_absolute() or ".." in relative.parts:raise ValueError("Only canonical run-relative files are allowed")
    path=(root/relative).resolve()
    if not path.is_relative_to(root.resolve()):raise ValueError("Whitelist file escapes run root")
    return path

def sensitive_json(value):
    forbidden={"wandb_api_key","hf_token","access_token","refresh_token","api_key","password","authorization","cookie","set-cookie"}
    if isinstance(value,dict):
        return any((str(key).lower() in forbidden and isinstance(item,str) and item.strip() and item!="<redacted>") or
                   sensitive_json(item) for key,item in value.items())
    if isinstance(value,list):return any(sensitive_json(item) for item in value)
    return False

def table_directory(root,acceptance,explicit=None):
    proof=read(acceptance) if Path(acceptance).is_file() else {}
    selected=Path(explicit or proof.get("table_statistics_directory") or "report/tables_v2")
    selected=(selected if selected.is_absolute() else Path(root)/selected).resolve()
    if not selected.is_relative_to((Path(root)/"report").resolve()):
        raise ValueError("Final table directory must be run-local report output")
    if explicit and proof.get("table_statistics_directory"):
        declared=Path(proof["table_statistics_directory"])
        declared=(declared if declared.is_absolute() else Path(root)/declared).resolve()
        if selected!=declared:raise ValueError("Explicit table directory differs from final review")
    return selected

def allowed_files(root,acceptance,table_dir=None):
    root=Path(root);issues=[];files=[]
    try:review_relative=str(Path(acceptance).resolve().relative_to(root.resolve()))
    except ValueError:raise ValueError("Final acceptance must be inside this run")
    review=read(acceptance) if Path(acceptance).is_file() else {}
    extra=review.get("protocol_metadata_files",[])
    if any(Path(item["path"]).suffix.lower()!=".json" for item in extra):
        raise ValueError("Additional protocol whitelist accepts JSON metadata only")
    td=table_directory(root,acceptance,table_dir)
    prefix=str(td.relative_to(root.resolve()))
    base=[name for name in BASE_FILES if not name.startswith("report/tables_v2/")]
    base += [prefix+"/"+name for name in ["tables.json","table_case_metrics.csv","table2_common_frame_mask.json","aggregation_migration.json"]]
    whitelist=base+PLOT_FILES+PLOT_DATA+[review_relative]+[item["path"] for item in extra]
    expected_extra={item["path"]:item["sha256"] for item in extra}
    if len(set(whitelist))!=len(whitelist):raise ValueError("Duplicate whitelist entry")
    for name in whitelist:
        path=located(root,name)
        if path.suffix.lower() not in {".json",".csv",".pdf",".png"}:raise ValueError("Prohibited artifact file type")
        if not path.is_file():issues.append("Missing file: "+name);continue
        if name in expected_extra and sha(path)!=expected_extra[name]:
            issues.append("Additional protocol metadata checksum mismatch: "+name);continue
        size=path.stat().st_size
        if size>MAX_FILE_BYTES:issues.append("File exceeds20MiB bound: "+name);continue
        if size<=0:issues.append("Empty file: "+name);continue
        if path.suffix in {".json",".csv"}:
            text=path.read_text()
            if any(re.search(pattern,text) for pattern in SECRET_PATTERNS) or (path.suffix==".json" and sensitive_json(json.loads(text))):
                issues.append("Possible credential text; publication refused: "+name);continue
        files.append(dict(relative=name,path=str(path),sha256=sha(path),bytes=size,
            role="curve_preview" if name in PLOT_FILES and name.endswith(".png") else "small_protocol_or_result_artifact"))
    if sum(f["bytes"] for f in files)>MAX_TOTAL_BYTES:issues.append("Artifact exceeds64MiB total bound")
    return files,issues

def manifest_items(path):
    text=Path(path).read_text()
    try:value=json.loads(text)
    except json.JSONDecodeError:return [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(value,list):return value
    if isinstance(value,dict):
        if "output" in value:return [value]
        for key in ["records","entries","tasks"]:
            if isinstance(value.get(key),list):return value[key]
    raise ValueError("Expected manifest must be a list or JSONL")

def expected_path(root,acceptance,explicit=None):
    proof=read(acceptance) if Path(acceptance).is_file() else {}
    selected=Path(explicit or proof.get("expected_manifest_path") or "expected_all_records.jsonl")
    selected=(selected if selected.is_absolute() else Path(root)/selected).resolve()
    if not selected.is_relative_to(Path(root).resolve()):raise ValueError("Expected manifest escapes run root")
    if explicit and proof.get("expected_manifest_path"):
        declared=Path(proof["expected_manifest_path"])
        declared=(declared if declared.is_absolute() else Path(root)/declared).resolve()
        if selected!=declared:raise ValueError("Explicit manifest differs from final-review manifest")
    return selected

def readiness(root,acceptance,files,expected_manifest,table_dir):
    root=Path(root);issues=[];coverage={}
    tables=Path(table_dir)/"tables.json"
    if not tables.is_file():return ["Final v2 table statistics unavailable"],coverage
    data=read(tables)
    if data.get("schema")!="paper_table_statistics_v2":issues.append("Table2 v2 metric-domain aggregation required")
    controlled=[row for panel in data.get("table1",{}).values() for row in panel]
    groups=controlled+data.get("table3",[])+data.get("table4",{}).get("rows",[])
    panels=data.get("table1",{})
    if not {"observed_development","independent_7source"}.issubset(panels) or any(len(rows)!=8 for rows in panels.values()) or len(data.get("table3",[]))!=9 or len(data.get("table4",{}).get("rows",[]))!=9:
        issues.append("Expected four-table configuration coverage is incomplete")
    if any(row.get("status")!="Ready" or not row.get("coverage",{}).get("protocol_complete") for row in groups):
        issues.append("One or more declared methods/cases/training seeds remain Pending")
    if data.get("table2",{}).get("status")!="Ready":issues.append("Thirteen-stream real-video comparison remains Pending")
    domain=data.get("table2",{}).get("domain",{})
    if domain.get("stream_count")!=13:issues.append("Exactly thirteen jointly evaluated streams are required")
    if not domain.get("PA_finiteness_does_not_filter_MVE_or_MPJPE"):issues.append("Position-domain protection against PA degeneracy not proved")
    if "all_PA_undefined_counts_zero" not in domain:issues.append("Actual PA-undefined counts not yet measured")
    meta=data.get("display_metadata",{})
    if meta.get("previously_observed") is not True or meta.get("unseen_generalization_claim_allowed") is not False:
        issues.append("Observed7-source exposure correction is not bound")
    if not Path(acceptance).is_file():return issues+["Final numerical/manual image acceptance unavailable"],coverage
    acceptance=read(acceptance)
    required=["complete","numerical_review_complete","visual_review_complete","all_executable_expected_tasks_terminal",
              "source_exposure_acknowledged"]
    if any(acceptance.get(k) is not True for k in required):
        issues.append("Final numerical/manual visual acceptance flags are incomplete")
    expected=Path(expected_manifest)
    if not expected.is_file() or acceptance.get("expected_manifest_sha256")!=sha(expected):
        issues.append("Final acceptance does not bind the exact expected-task manifest")
    actual_count=0;not_terminal=0;panel_ids={};case_cache={}
    if expected.is_file():
        for item in manifest_items(expected):
            actual_count+=1
            out=Path(item["output"])
            if not out.resolve().is_relative_to(root.resolve()):not_terminal+=1;issues.append("Expected score escapes run root");continue
            if not out.is_file():not_terminal+=1;continue
            record=read(out)
            descriptor=record
            if not record.get("dataset") and item.get("case_json"):
                cp=Path(item["case_json"]).resolve()
                if cp.is_relative_to(root.resolve()) and cp.is_file():
                    if str(cp) not in case_cache:case_cache[str(cp)]=read(cp)
                    descriptor=case_cache[str(cp)]
            if descriptor.get("dataset")=="bedlam":
                panel=record.get("panel") or item.get("panel") or descriptor.get("panel")
                ident=record.get("id") or descriptor.get("id")
                panel_ids.setdefault(panel,set()).add(ident)
            if record.get("status") in [None,"pending","running","queued","waiting_dependencies"]:not_terminal+=1
        if acceptance.get("expected_state_count")!=actual_count:issues.append("Acceptance expected-state count differs")
        if not_terminal:issues.append(f"{not_terminal} expected states lack final score/failure records")
    coverage.update(expected_states=actual_count,nonterminal_states=not_terminal,
        expected_manifest_relative=str(expected.resolve().relative_to(root.resolve())),
        controlled_panel_counts={key:len(value) for key,value in panel_ids.items()})
    if expected.is_file() and data.get("expected_records_sha256")!=sha(expected):
        issues.append("Table statistics do not bind the selected final expected manifest")
    for panel,ids in panel_ids.items():
        rows=panels.get(panel,[])
        if len(rows)!=8 or any(row.get("coverage",{}).get("total_conditions")!=len(ids) for row in rows):
            issues.append("Controlled panel missing from final tables or has wrong denominator: "+str(panel))
    for panel,total in acceptance.get("required_controlled_panels",{}).items():
        if panel not in panels or len(panel_ids.get(panel,set()))!=total:
            issues.append("Explicitly required final controlled scope not complete: "+panel)
    # Every uploaded plot must be the exact media actually reviewed by the root.
    by_name={f["relative"]:f for f in files}
    reviewed=acceptance.get("reviewed_plot_sha256",{})
    for name in PLOT_FILES:
        if name not in by_name or reviewed.get(name)!=by_name[name]["sha256"]:
            issues.append("Plot lacks SHA-bound actual review: "+name)
    references=acceptance.get("review_records",[])
    if not references:issues.append("No numerical/qualitative review evidence references")
    for item in references:
        try:path=located(root,item["path"])
        except (ValueError,KeyError):issues.append("Invalid review evidence path");continue
        if not path.is_file() or sha(path)!=item.get("sha256"):issues.append("Review evidence checksum mismatch")
    blocked={item["dataset"] for item in data.get("table2",{}).get("blocked_tracks",[])}
    if not blocked.issubset(set(acceptance.get("acknowledged_blocked_tracks",[]))):
        issues.append("Blocked external tracks are not explicitly acknowledged")
    return issues,coverage

def prepare(root=RUN,acceptance=None,expected_manifest=None,table_dir=None):
    root=Path(root);acceptance=Path(acceptance or root/"acceptance/final_review.json")
    chosen=expected_path(root,acceptance,expected_manifest)
    td=table_directory(root,acceptance,table_dir)
    files,issues=allowed_files(root,acceptance,td)
    more,coverage=readiness(root,acceptance,files,chosen,td);issues+=more
    payload=dict(schema="paper_final_wandb_payload_v1",entity=ENTITY,project=PROJECT,stable_run_id=RUN_ID,
        source_sha256=sha(SOURCE),run_root=str(root.resolve()),acceptance_relative=str(acceptance.resolve().relative_to(root.resolve())),expected_manifest_relative=str(chosen.relative_to(root.resolve())),table_directory_relative=str(td.relative_to(root.resolve())),files=files,total_bytes=sum(f["bytes"] for f in files),
        max_file_bytes=MAX_FILE_BYTES,max_total_bytes=MAX_TOTAL_BYTES,coverage=coverage,
        ready=not issues,blocking_issues=issues,online_upload_attempted=False,manifest_phase="Immutable pre-publication plan; transport result is recorded separately",
        no_RGB_videos_datasets_predictions_or_weights=True,no_environment_or_auth_material_logged=True)
    payload["payload_sha256"]=digest({k:v for k,v in payload.items() if k not in ["ready","blocking_issues","online_upload_attempted"]})
    return payload

def log_tables(wandb,data):
    # Compact scalar tables and source-level confidence inputs; raw case CSV stays in Artifact.
    sections={"table1":[dict(x,panel=panel) for panel,rows in data["table1"].items() for x in rows],
              "table3":data["table3"],"table4":data["table4"]["rows"]}
    result={};source_rows=[]
    columns=["Panel","Backbone","Method","Metric","Mean","Seed SD","CI Low","CI High","Reference",
             "Evaluated","Total","Fallback Conditions","NA Conditions"]
    for name,rows in sections.items():
        values=[]
        for row in rows:
            cov=row["coverage"]
            for metric,absolute in row["absolute"].items():
                values.append([row.get("panel","observed_development"),row["backbone"],row["label"],metric,
                    absolute.get("mean"),absolute.get("seed_sd"),None,None,"absolute",
                    absolute.get("common_evaluated_conditions"),cov["total_conditions"],
                    cov["fallback_conditions_any_seed"],cov["NA_conditions_any_seed"]])
            for ref in ["paired_frozen","paired_reference"]:
                for metric,paired in row.get(ref,{}).items():
                    ci=paired.get("ci95") or [None,None]
                    values.append([row.get("panel","observed_development"),row["backbone"],row["label"],metric,
                        paired.get("mean"),paired.get("seed_sd"),ci[0],ci[1],ref,
                        paired.get("evaluated_conditions"),cov["total_conditions"],
                        cov["fallback_conditions_any_seed"],cov["NA_conditions_any_seed"]])
                    for source,delta in paired.get("per_source",{}).items():
                        source_rows.append([name,row.get("panel"),row["backbone"],row["label"],metric,ref,source,delta])
        result["tables/"+name]=wandb.Table(columns=columns,data=values)
    values=[]
    for row in data["table2"]["rows"]:
        for metric,s in row["common_frameweighted"].items():
            values.append([row["label"],metric,s.get("mean"),s.get("seed_sd"),
                data["table2"]["domain"]["per_metric_frame_counts"][metric],
                row["coverage"]["evaluated_common_conditions"],row["coverage"]["total_conditions"],
                row["coverage"]["failure_conditions_any_seed"]])
    result["tables/table2"]=wandb.Table(columns=["Method","Metric","Frame-weighted Mean","Seed SD","Common Frames",
        "Native Evaluated","Total","Native Failure Conditions"],data=values)
    result["tables/source_paired_deltas"]=wandb.Table(columns=["Table","Panel","Backbone","Method","Metric","Reference","Source","Delta"],data=source_rows)
    return result

def publish(payload,root=RUN):
    if not payload["ready"]:raise RuntimeError("Cannot publish incomplete or unreviewed results")
    if Path(root).resolve()!=RUN.resolve():raise RuntimeError("Synthetic/alternate roots are never publishable")
    if prepare(root,Path(root)/payload["acceptance_relative"],Path(root)/payload["expected_manifest_relative"],Path(root)/payload["table_directory_relative"])["payload_sha256"]!=payload["payload_sha256"]:raise RuntimeError("Publication inputs changed after readiness")
    receipt_path=DEST/"publish_receipt.json"
    if receipt_path.is_file():
        previous=read(receipt_path)
        if previous.get("complete"):
            if previous["payload_sha256"]!=payload["payload_sha256"]:raise RuntimeError("Completed stable eval run payload changed")
            return previous
    import wandb
    data=read(RUN/payload["table_directory_relative"]/"tables.json")
    config=dict(protocol_sha256=sha(RUN/"protocol.json"),table_statistics_sha256=sha(RUN/payload["table_directory_relative"]/"tables.json"),
        expected_manifest_sha256=sha(RUN/payload["expected_manifest_relative"]),payload_sha256=payload["payload_sha256"],
        main_N=2,main_K=3,sampling_steps=50,training_seeds=[11,29,47],
        data_scope="Declared controlled panels; original7-source re-evaluation is observed; known-camera EMDB120-frame custom chunks",
        controlled_panel_ids=sorted(data["table1"]),
        original_7source_unseen_generalization_claim=False,pretrained_backbone_overlap_verified=False,
        costs_not_claimed_as_advantage=True,raw_media_datasets_weights_predictions_uploaded=False,
        blocked_external_tracks=[x["dataset"] for x in data["table2"].get("blocked_tracks",[])],
        publication_helper_sha256=payload["source_sha256"],
        metric_core_sha256=data.get("metric_source_sha256"),
        table_aggregation_source_sha256=data.get("source_sha256"))
    settings=wandb.Settings(disable_code=True,disable_git=True,x_disable_stats=True,quiet=True,silent=True,init_timeout=60)
    run=None;phase="init"
    try:
        run=wandb.init(entity=ENTITY,project=PROJECT,id=RUN_ID,resume="allow",job_type="paper-evaluation",
            name="Paper evaluation — final declared panels",config=config,mode="online",save_code=False,
            dir=str(DEST),settings=settings)
        if getattr(run,"offline",False):raise RuntimeError("Online publication was not established")
        phase="log_final_tables"
        values=log_tables(wandb,data)
        for file in payload["files"]:
            if file["role"]=="curve_preview":values["curves/"+Path(file["relative"]).stem]=wandb.Image(file["path"])
        run.log(values)
        phase="upload_small_artifact"
        artifact=wandb.Artifact("paper-evaluation-20261029-v1-final",type="paper-evaluation",
            metadata=dict(payload_sha256=payload["payload_sha256"],protocol_sha256=config["protocol_sha256"],
                contains_previously_observed_scope=True,raw_media_not_included=True))
        for file in payload["files"]:artifact.add_file(file["path"],name=file["relative"])
        artifact.add_file(str(DEST/"payload_manifest.json"),name="publication/payload_manifest.json")
        logged=run.log_artifact(artifact,aliases=["final",payload["payload_sha256"][:12]])
        committed=logged.wait(timeout=180)
        if str(committed.state).upper()!="COMMITTED":raise RuntimeError("Artifact commit unconfirmed")
        if any(sha(file["path"])!=file["sha256"] for file in payload["files"]):
            raise RuntimeError("Whitelisted files changed during upload")
        run.summary["publication/payload_sha256"]=payload["payload_sha256"]
        run.summary["publication/executable_protocol_complete"]=True
        run.summary["publication/all_requested_datasets_complete"]=not bool(config["blocked_external_tracks"])
        run.summary["publication/blocked_external_tracks"]=config["blocked_external_tracks"]
        run.summary["publication/source_scope"]="Original7-source panel previously observed; see declared controlled panels"
        url=run.url;artifact_id=committed.id;version=committed.version
        phase="finish_and_verify"
        run.finish(exit_code=0);run=None
        verified=False
        for _ in range(12):
            remote=wandb.Api(timeout=30).run(f"{ENTITY}/{PROJECT}/{RUN_ID}")
            if remote.summary.get("publication/payload_sha256")==payload["payload_sha256"] and remote.state=="finished":
                verified=True;break
            time.sleep(5)
        if not verified:raise RuntimeError("Final remote run state not verified")
        receipt=dict(complete=True,status="published_and_verified",payload_sha256=payload["payload_sha256"],
            run_id=RUN_ID,run_url=url,artifact_id=artifact_id,artifact_version=version,
            artifact_committed=True,remote_run_finished_verified=True,files=len(payload["files"]),
            no_large_data_uploaded=True)
        write(receipt_path,receipt);return receipt
    except BaseException as error:
        if run is not None:
            try:run.finish(exit_code=1)
            except BaseException:pass
        failure=dict(complete=False,status="publish_failed_or_unverified",phase=phase,error_type=type(error).__name__,
            payload_sha256=payload["payload_sha256"],run_id=RUN_ID,network_failure_never_counts_as_acceptance=True)
        write(receipt_path,failure)
        raise RuntimeError("Final W&B publication failed or remains unverified") from None

def main():
    p=argparse.ArgumentParser();group=p.add_mutually_exclusive_group()
    group.add_argument("--dry-run",action="store_true");group.add_argument("--publish",action="store_true")
    p.add_argument("--acceptance",type=Path,default=RUN/"acceptance/final_review.json");p.add_argument("--expected-manifest",type=Path);p.add_argument("--table-directory",type=Path);args=p.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    payload=prepare(RUN,args.acceptance,args.expected_manifest,args.table_directory);write(DEST/"payload_manifest.json",payload)
    if not args.publish:
        result=dict(complete=False,ready=payload["ready"],status="dry_run_ready" if payload["ready"] else "dry_run_rejected_incomplete",
            upload_attempted=False,payload_sha256=payload["payload_sha256"],blocking_issues=payload["blocking_issues"],
            whitelisted_files=len(payload["files"]),total_bytes=payload["total_bytes"])
        write(DEST/"dry_run.json",result);print(json.dumps(result,ensure_ascii=False));raise SystemExit(0 if payload["ready"] else 2)
    if not payload["ready"]:
        print(json.dumps(dict(status="publish_rejected_incomplete",blocking_issues=payload["blocking_issues"]),ensure_ascii=False))
        raise SystemExit(2)
    try:result=publish(payload)
    except RuntimeError:
        print(json.dumps(dict(status="publish_failed_or_unverified",receipt=str(DEST/"publish_receipt.json"))));raise SystemExit(1)
    print(json.dumps(result))
if __name__=="__main__":main()
