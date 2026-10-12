"""Pinned BEDLAM source acquisition for the project research split.

Archives are verified against HF's pinned LFS SHA256 before safe extraction.
This does not certify a dataset as ready for training or as an official benchmark.
"""
from pathlib import Path, PurePosixPath
import argparse, concurrent.futures, hashlib, json, os, shutil, tarfile, time
import requests
from huggingface_hub import get_token
ROOT=Path(__file__).resolve().parents[1]
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM')
REV='348c7f7c5eaf6665470c7ee0c4b73f1bdf7fb289'
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2)+'\n');q.replace(p)
def segmented_tail(url,part,total,headers):
 """Verified byte ranges resume a prefix without downloading it again."""
 offset=part.stat().st_size;directory=part.parent/'range_chunks'/part.name;directory.mkdir(parents=True,exist_ok=True)
 spans=[(start,min(start+(32<<20),total)) for start in range(offset,total,32<<20)]
 def fetch(span):
  start,stop=span;dest=directory/f'{start}_{stop}.chunk'
  if dest.exists() and dest.stat().st_size==stop-start:return dest
  for attempt in range(12):
   try:
    request_headers={**headers,'Range':f'bytes={start}-{stop-1}'}
    with requests.get(url,headers=request_headers,stream=True,timeout=(30,120)) as r:
     r.raise_for_status()
     if r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-{stop-1}/'):raise ValueError('Exact byte range not honored')
     tmp=dest.with_suffix('.partial')
     with tmp.open('wb') as f:
      for block in r.iter_content(1<<20):
       if block:f.write(block)
    if tmp.stat().st_size!=stop-start:raise ValueError('Range length mismatch')
    tmp.replace(dest);return dest
   except Exception:
    if attempt==11:raise RuntimeError('Byte range download failed') from None
    time.sleep(min(2**attempt,20))
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  chunks=list(pool.map(fetch,spans))
 # Write the resumed result separately: a crash cannot invalidate its prefix.
 assembled=part.with_suffix(part.suffix+'.assembled')
 with assembled.open('wb') as f:
  with part.open('rb') as src:shutil.copyfileobj(src,f,8<<20)
  for chunk in chunks:
   with chunk.open('rb') as src:shutil.copyfileobj(src,f,8<<20)
 assembled.replace(part);shutil.rmtree(directory)
def acquire(item):
 batch=item['path'].split('/')[0];kind='videos' if item['path'].endswith('_mp4.tar') else 'scene_metadata'
 target=DATA/'raw/formal_v1/archives'/Path(item['path']).name
 target.parent.mkdir(parents=True,exist_ok=True)
 # Reuse the previously verified pilot archive by a local hardlink.
 old=DATA/'raw'/target.name
 if not target.exists() and old.exists() and old.stat().st_size==item['size'] and digest(old)==item['sha256']:os.link(old,target)
 for attempt in range(24):
  if target.exists():
   if target.stat().st_size==item['size'] and digest(target)==item['sha256']:break
   raise ValueError('Existing completed archive hash mismatch: '+target.name)
  part=target.with_suffix(target.suffix+'.partial');offset=part.stat().st_size if part.exists() else 0
  if offset==item['size']:
   if digest(part)==item['sha256']:part.replace(target);continue
   part.unlink();offset=0
  if offset>item['size']:raise ValueError('Partial archive exceeds declared size')
  headers={'Authorization':'Bearer '+get_token()}
  if offset:headers['Range']='bytes='+str(offset)+'-'
  url='https://huggingface.co/datasets/Intelligent-Systems/BEDLAM/resolve/'+REV+'/'+item['path']
  try:
   if offset and item['size']-offset>=64<<20:
    segmented_tail(url,part,item['size'],headers)
    if part.stat().st_size!=item['size'] or digest(part)!=item['sha256']:
     part.unlink();raise ValueError('Segmented archive integrity failure')
    part.replace(target);continue
   with requests.get(url,headers=headers,stream=True,timeout=(30,120)) as r:
    r.raise_for_status()
    mode='ab' if offset and r.status_code==206 else 'wb'
    if mode=='ab' and not r.headers.get('Content-Range','').startswith('bytes '+str(offset)+'-'):raise ValueError('Unexpected range')
    with part.open(mode) as f:
     for block in r.iter_content(8<<20):
      if block:f.write(block)
   if part.stat().st_size!=item['size'] or digest(part)!=item['sha256']:
    part.unlink();raise ValueError('Downloaded archive integrity failure')
   part.replace(target)
  except Exception as e:
   print(json.dumps({'archive':target.name,'retry':attempt,'error_type':type(e).__name__}),flush=True)
   if attempt==23:raise RuntimeError('Acquisition failed: '+target.name) from None
   time.sleep(min(2**attempt,30))
 else:raise RuntimeError('Unverified archive')
 out=DATA/'raw/formal_v1'/kind/batch;stamp=out/'extraction.json'
 if stamp.exists() and json.loads(stamp.read_text())['archive_sha256']==item['sha256']:return json.loads(stamp.read_text())
 out.mkdir(parents=True,exist_ok=True);members=[]
 with tarfile.open(target,'r:*') as tar:
  for m in tar:
   p=PurePosixPath(m.name)
   if p.is_absolute() or '..' in p.parts or '\\' in m.name or m.issym() or m.islnk():raise ValueError('Unsafe archive member')
   if not m.isfile():continue
   if (kind=='videos' and p.suffix!='.mp4') or (kind=='scene_metadata' and p.suffix!='.csv'):continue
   dest=out.joinpath(*p.parts);dest.parent.mkdir(parents=True,exist_ok=True)
   if dest.exists() and dest.stat().st_size==m.size:pass
   else:
    tmp=dest.with_suffix(dest.suffix+'.partial')
    with tar.extractfile(m) as src,tmp.open('wb') as dst:shutil.copyfileobj(src,dst,8<<20)
    tmp.replace(dest)
   members.append({'path':str(dest),'bytes':m.size})
 result={'batch':batch,'kind':kind,'archive':str(target),'archive_sha256':item['sha256'],'archive_bytes':item['size'],'members':members}
 save(stamp,result);print(json.dumps({'batch':batch,'kind':kind,'verified':True,'files':len(members)}),flush=True);return result
def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 catalog=json.loads((DATA/'manifests/formal_remote_catalog.json').read_text())
 selected=[x for x in catalog if x['path'].endswith(('_mp4.tar','_gt.tar.gz'))]
 if any(not x['sha256'] or x['size']<=0 for x in selected):raise ValueError('Unpinned archive')
 save(DATA/'manifests/formal_v1/acquisition_plan.json',{'repo':'Intelligent-Systems/BEDLAM','revision':REV,'archives':selected,'bytes':sum(x['size'] for x in selected),'scope':'all MP4 and scene/camera archives exposed by this pinned HF revision; not PNG images/masks or an official evaluation split'})
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:results=list(pool.map(acquire,selected))
 save(DATA/'manifests/formal_v1/acquisition_report.json',{'revision':REV,'archive_count':len(results),'verified_bytes':sum(x['archive_bytes'] for x in results),'batches':len({x['batch'] for x in results}),'results':results,'training_ready':False})
if __name__=='__main__':main()
