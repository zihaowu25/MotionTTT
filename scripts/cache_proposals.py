"""Build an episode bank from sanitized evidence, with per-mask cache keys."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from motionttt.paths import ProjectPaths
from motionttt.runtime import select_device,resolve_path
from motionttt.workflow import read_experiment,provider_from_config,build_from_observations,cache_from_config,extractor_from_config
from motionttt.data.clip_dataset import ClipDataset


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--config",required=True);p.add_argument("--manifest",required=True)
    p.add_argument("--paths");p.add_argument("--split");p.add_argument("--device",default="cuda")
    p.add_argument("--debug",action="store_true");p.add_argument("--limit",type=int)
    p.add_argument("--output",default="{assets_root}/manifests/task_bank.json");a=p.parse_args()
    paths=ProjectPaths.load(a.paths);config=read_experiment(a.config,paths);device=select_device(a.device)
    dataset=ClipDataset(resolve_path(a.manifest,paths),split=a.split,load_labels=False,allow_diagnostic=a.debug)
    provider=provider_from_config(config,paths,device);cache=cache_from_config(paths);records=[]
    extractor=extractor_from_config(config,paths)
    for i in range(min(len(dataset),a.limit if a.limit is not None else len(dataset))):
        obs,_,row=dataset[i];obs=obs.to(device)
        ep=build_from_observations(obs,None,provider,config,paths,cache,int(config.get("seed",20261003))+i,extractor)
        records.append({"clip_id":obs.clip_id,"source_group":obs.source_group,
             "support":[item.task.cache_key for item in ep.support],"query":ep.query_task.cache_key,
             "final":ep.final_task.cache_key,"protocol":ep.final_task.protocol,
             "labels_loaded":False})
    target=resolve_path(a.output,paths);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps({"schema_version":1,"tasks":records},indent=2)+"\n")
    print(json.dumps({"clips":len(records),"task_bank":str(target)}))
if __name__=="__main__":main()
