"""Fetch a bounded, pinned official BEDLAM subset using existing HF credentials."""
import argparse, hashlib, json, os, shutil, sys, tarfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import requests
from huggingface_hub import get_token
from motionttt.paths import ProjectPaths
from motionttt.data.diagnostics import sha256_file

def download_verified(session, headers, url, resource, destination):
    expected=resource["lfs"]["sha256"]
    if destination.exists() and sha256_file(destination)==expected:
        return
    if resource["size"]>128*1024*1024:
        raise ValueError("Resource exceeds the pilot download cap")
    response=session.get(url,headers=headers,stream=True,timeout=(8,30))
    response.raise_for_status()
    temporary=destination.with_suffix(destination.suffix+".partial")
    digest=hashlib.sha256();received=0
    try:
        with temporary.open("wb") as stream:
            for chunk in response.iter_content(1024*1024):
                received+=len(chunk)
                if received>resource["size"]:
                    raise ValueError("Unexpected download size")
                stream.write(chunk);digest.update(chunk)
        if received!=resource["size"] or digest.hexdigest()!=expected:
            raise ValueError("Official resource integrity check failed")
        temporary.replace(destination)
    finally:
        response.close()
        if temporary.exists():temporary.unlink()

def extract_selected(archive, output, suffix=None, limit=None):
    output.mkdir(parents=True,exist_ok=True)
    files=[]
    with tarfile.open(archive) as bundle:
        for member in bundle:
            if not member.isfile() or (suffix and not member.name.endswith(suffix)):
                continue
            relative=Path(member.name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe archive path")
            target=output/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            with bundle.extractfile(member) as source,target.open("wb") as stream:
                shutil.copyfileobj(source,stream)
            files.append(str(target))
            if limit and len(files)>=limit:break
    return files

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--paths")
    parser.add_argument("--download",action="store_true");args=parser.parse_args()
    paths=ProjectPaths.load(args.paths)
    source_file=paths.dataset("BEDLAM/manifests/pilot_source.json")
    source=json.loads(source_file.read_text())
    repo=source["repo_id"];revision=source["revision"]
    token=get_token()
    headers={"Authorization":"Bearer "+token} if token else {}
    session=requests.Session()
    proxy=os.environ.get("HTTPS_PROXY")
    if proxy:session.proxies={"http":proxy,"https":proxy}
    resource=source["scene_archive"]
    url=f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{resource['rfilename']}"
    report={"repo_id":repo,"revision":revision,"credentials_present":bool(token),
            "dataset_root":str(paths.dataset("BEDLAM")),"downloaded":False}
    try:
        response=session.get(url,headers=headers,stream=True,timeout=(8,30))
        report.update({"status_code":response.status_code,"error_code":response.headers.get("X-Error-Code"),
                       "access_granted":response.status_code==200})
        response.close()
        if report["access_granted"] and args.download:
            downloads=[]
            raw=paths.dataset("BEDLAM/raw")
            for kind in ["scene_archive","video_archive"]:
                resource=source[kind]
                destination=raw/Path(resource["rfilename"]).name
                url=f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{resource['rfilename']}"
                download_verified(session,headers,url,resource,destination)
                downloads.append({"kind":kind,"path":str(destination),"sha256":sha256_file(destination),
                                  "bytes":destination.stat().st_size})
            scenes=extract_selected(Path(downloads[0]["path"]),raw/"scene_metadata")
            videos=extract_selected(Path(downloads[1]["path"]),raw/"videos",suffix=".mp4",limit=20)
            report.update({"downloaded":True,"resources":downloads,"extracted_scene_files":len(scenes),
                           "extracted_videos":videos,"body_motion_parameters_ready":False})
    except Exception as error:
        # Log only the exception type; CDN URLs can contain signed query credentials.
        report["exception_type"]=type(error).__name__
    paths.asset("diagnostics/bedlam_access.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    if not report.get("access_granted") or (args.download and not report.get("downloaded")):
        raise SystemExit(2)
if __name__=="__main__":main()
