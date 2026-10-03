"""JSONL is always available; optional W&B receives no credentials/media."""
from pathlib import Path
import json,time


def sanitize_config(value):
    if isinstance(value,dict):
        return {k:sanitize_config(v) for k,v in value.items()
                if not any(s in k.lower() for s in ("token","password","secret","api_key","cookie"))}
    if isinstance(value,(list,tuple)):return [sanitize_config(x) for x in value]
    if isinstance(value,(str,int,float,bool)) or value is None:return value
    raise TypeError("Configuration must contain JSON values")


class ExperimentLogger:
    def __init__(self,directory,config,mode="disabled",project="motionttt",entity=None,run_id=None):
        if mode not in ("disabled","offline","online"):raise ValueError("Invalid W&B mode")
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.file=(self.directory/"metrics.jsonl").open("a")
        self.run=None
        if mode!="disabled":
            import wandb
            self.run=wandb.init(project=project,entity=entity,config=sanitize_config(config),
                dir=str(self.directory),mode=mode,id=run_id,resume="allow")
    def log(self,metrics,step):
        row={"step":int(step),"time_unix":time.time(),**sanitize_config(metrics)}
        self.file.write(json.dumps(row,allow_nan=False)+"\n");self.file.flush()
        if self.run is not None:self.run.log(sanitize_config(metrics),step=step)
    def close(self):
        self.file.close()
        if self.run is not None:self.run.finish()
