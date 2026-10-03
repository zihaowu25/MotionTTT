"""Choose a currently idle GPU and launch a bounded reconstruction check."""
import argparse,datetime,json,os,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from motionttt.paths import ProjectPaths

def idle_cards():
    active=set(subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader"],text=True).splitlines())
    cards=[]
    for line in subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,name,memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True).splitlines():
        index,uuid,name,memory,util=[x.strip() for x in line.split(",")]
        if int(memory)<200 and int(util)<=5 and uuid not in active:
            cards.append({"index":int(index),"uuid":uuid,"name":name,"memory_used_mib":int(memory),"utilization_percent":int(util)})
    return cards

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--paths")
    parser.add_argument("--inspect-only",action="store_true");args=parser.parse_args()
    paths=ProjectPaths.load(args.paths)
    first={x["uuid"] for x in idle_cards()};time.sleep(1)
    eligible=[x for x in idle_cards() if x["uuid"] in first]
    if not eligible:raise RuntimeError("No GPU stayed idle across both checks")
    selection=max(eligible,key=lambda x:x["index"])
    selection["checked_at_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
    if args.inspect_only:
        print(json.dumps(selection,indent=2));return
    paths.asset("manifests/gpu_selection.json").write_text(json.dumps(selection,indent=2))
    env=os.environ.copy();env.update({"CUDA_VISIBLE_DEVICES":selection["uuid"],
             "OMP_NUM_THREADS":"4","OPENBLAS_NUM_THREADS":"4","MPLBACKEND":"Agg"})
    command=[sys.executable,"-u",str(paths.project_root/"scripts/run_gpu_smoke.py")]
    if args.paths:command+=["--paths",args.paths]
    print("Selected GPU",selection["index"],flush=True)
    log=paths.asset("logs/gpu_smoke.log")
    with log.open("w") as stream:
        result=subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_text()[-4000:]);raise SystemExit(result.returncode)
    print(paths.asset("diagnostics/gpu_smoke.json").read_text())
if __name__=="__main__":main()
