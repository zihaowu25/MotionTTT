"""Configuration and explicit single-GPU execution helpers."""
from pathlib import Path
import dataclasses,hashlib,json,os,subprocess,time
import torch
from motionttt.paths import rebase_dataset_references


def load_config(path):
    path=Path(path)
    if path.suffix==".json":return rebase_dataset_references(json.loads(path.read_text()))
    if path.suffix in (".yaml",".yml"):
        import yaml
        return rebase_dataset_references(yaml.safe_load(path.read_text()))
    raise ValueError("Expected JSON or YAML configuration")


def sha256_file(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):digest.update(block)
    return digest.hexdigest()


def select_device(name):
    if name=="cpu":return torch.device("cpu")
    if name not in ("cuda","auto"):raise ValueError("device must be cpu/cuda/auto")
    if torch.cuda.is_initialized():
        if torch.cuda.device_count()!=1:raise RuntimeError("CUDA was initialized before choosing one GPU")
        return torch.device("cuda:0")
    def idle():
        busy=set(subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader"],text=True).splitlines())
        rows=[]
        for row in subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True).splitlines():
            index,uuid,memory,util=[s.strip() for s in row.split(",")]
            if int(memory)<200 and int(util)<=5 and uuid not in busy:rows.append((int(index),uuid))
        return rows
    provided=os.environ.get("CUDA_VISIBLE_DEVICES")
    first=idle();time.sleep(1);second=idle()
    eligible=[item for item in second if item in first]
    if provided:
        eligible=[item for item in eligible if provided in (str(item[0]),item[1])]
    if not eligible:
        if name=="auto" and not provided:return torch.device("cpu")
        raise RuntimeError("No explicitly permitted GPU stayed idle")
    chosen=max(eligible)
    os.environ["CUDA_VISIBLE_DEVICES"]=chosen[1]
    if torch.cuda.device_count()!=1:raise RuntimeError("Expose exactly one GPU")
    return torch.device("cuda:0")


def resolve_path(value,paths):
    roots={"project_root":paths.project_root,"dataset_root":paths.dataset_root,"assets_root":paths.assets_root}
    text=str(value)
    for name,root in roots.items():text=text.replace("{"+name+"}",str(root))
    result=Path(text)
    return result if result.is_absolute() else paths.project_root/result
