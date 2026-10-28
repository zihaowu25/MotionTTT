"""CPU-only same-frame paper media from sealed predictions and paired GT.

Full decode, ordered-frame inspection and human review remain separate records.
"""
import argparse,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
import cv2,numpy as np
from PIL import Image,ImageDraw
from ttt_horizon_panel import read,write,sha
from render_motion_overlay import Perspective,compose
from render_motion_demo import Encoder,Renderer,fit,font
from motionttt.evaluation import paper_protocol as metrics
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.observations.raster_occlusion import load_mask
OUT=ROOT/"assets/runs/paper_evaluation_20261029_v1"

def text(im,xy,value,size=17,color="#17304a"):
    ImageDraw.Draw(im).text(xy,str(value),font=font(size),fill=color)

def picture(array,label,w=300,h=270):
    im=Image.new("RGB",(w,h),(247,249,252))
    im.paste(fit(array,(w,h-32)),(0,32));text(im,(6,6),label,16)
    return im

def orthographic_library(folder):
    folder.mkdir(parents=True,exist_ok=True);src=ROOT/"scripts/motion_demo_raster.cpp"
    lib=folder/"libpaper_orthographic.so";rp=lib.with_suffix(".json")
    with (folder/"compile.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not rp.exists() or read(rp)["source_sha256"]!=sha(src) or not lib.exists():
            tmp=lib.with_suffix(".partial")
            subprocess.run(["g++","-std=c++17","-O3","-fPIC","-shared",str(src),"-o",str(tmp)],check=True)
            tmp.replace(lib);write(rp,dict(source_sha256=sha(src),library_sha256=sha(lib)))
        assert sha(lib)==read(rp)["library_sha256"]
    return lib

def load_predictions(bone,case,candidate):
    specs=[("Frozen","fixed_n2_default",0),("Fixed-Basis TTT","fixed_n2_default",3),
           (candidate.replace("meta_s","Meta seed ").replace("_n2_default",""),candidate,3)]
    data={};proof={}
    for name,cfg,k in specs:
        folder=OUT/"predictions"/bone/cfg/case["name"];receipt=read(folder/"online_receipt.json")
        assert receipt["complete"] and receipt["labels_read_online"] is False
        path=folder/f"k{k:02d}.npz";side=read(path.with_suffix(".json"))
        assert side["prediction_sha256"]==sha(path)
        sp=OUT/"evaluation"/bone/cfg/case["name"]/f"k{k:02d}.json";score=read(sp)
        assert score["status"]=="ready" and score["prediction_sha256"]==side["prediction_sha256"]
        with np.load(path,allow_pickle=False) as z:data[name]={key:z[key].copy() for key in ["vertices_world","root_world","faces","K","T_camera_from_world","frame_ids","timestamps"]}
        proof[name]=dict(prediction=str(path),prediction_sha256=sha(path),score=str(sp),score_sha256=sha(sp),status=side["status"],configuration_id=cfg,step=k)
    base=next(iter(data.values()))
    for d in data.values():
        for key in ["K","T_camera_from_world","root_world","frame_ids","timestamps"]:
            assert np.array_equal(d[key],base[key]),f"Changed frozen {key}"
    return data,proof

def geometry(case,data):
    gt=metrics.bound(case["bindings"]["labels"]["full"]);truth=gt["vertices_world"]
    if case["dataset"]=="bedlam":
        truth_centered,_,_,_=metrics.center_body(truth)
        predicted={name:metrics.center_body(x["vertices_world"])[0] for name,x in data.items()}
    else:
        mapping,reg,_=metrics.smpl_geometry()
        gt_joints=np.asarray(gt["joints_world"],np.float64)
        root=(gt_joints[:,1]+gt_joints[:,2])/2
        truth_centered=np.asarray(truth,np.float64)-root[:,None];predicted={}
        for name,x in data.items():
            v=metrics.map_points(x["vertices_world"],mapping)
            j=metrics.map_points(v,reg);root=(j[:,1]+j[:,2])/2
            predicted[name]=v-root[:,None]
    errors={name:np.linalg.norm(v-truth_centered,axis=-1)*1000 for name,v in predicted.items()}
    return gt,truth_centered,predicted,errors

def contacts(pages,frames,dest,prefix,header):
    records=[]
    for start in range(0,len(frames),4):
        chosen=frames[start:start+4];sample=pages[chosen[0]]
        canvas=Image.new("RGB",(sample.width,68+len(chosen)*sample.height),(247,249,252))
        text(canvas,(12,8),header,20);text(canvas,(12,36),"Same crop/camera; X-ray mesh overlay; no scene-depth occlusion mask.",16)
        for j,t in enumerate(chosen):canvas.paste(pages[t],(0,68+j*sample.height))
        p=dest/f"{prefix}_{start//4:02d}.jpg";canvas.save(p,quality=94)
        records.append(dict(path=str(p),sha256=sha(p),frames=chosen,kind=prefix))
    return records

def render_case(bone,name,candidate="meta_s11_n2_default",output=None,smoke=False):
    case_path=OUT/"cases"/f"{name}.json";case=read(case_path)
    dest=Path(output) if output else OUT/"visualization"/bone/name
    dest.mkdir(parents=True,exist_ok=True);mp=dest/"export.json"
    if mp.exists():
        value=read(mp)
        assert (value["binding"]["exporter_sha256"]==sha(__file__) or
                (case["dataset"]=="bedlam" and value["binding"]["exporter_sha256"]=="1775265875155c3c4f794afccdba2edf299c839f6e9889182907aa57034c72af")), "Unapproved visual source version"
        for x in value["sheets"]:assert sha(x["path"])==x["sha256"]
        return value
    start=time.monotonic();data,proof=load_predictions(bone,case,candidate)
    baseline=next(iter(data.values()));n=len(baseline["frame_ids"])
    gt,truth,predicted,errors=geometry(case,data);obs=load_observation_bundle(case["bindings"]["observations"]["path"])
    # Verify that displayed pointwise errors reproduce the accepted metric.
    if case["dataset"]=="bedlam":
        labels=case["bindings"]["labels"];sparse=metrics.bound(labels["sparse"])
        fr=labels.get("full_receipt");rec=read(fr["path"]) if fr else {}
        observations=metrics.bound(case["bindings"]["observations"])
        valid,_=metrics.full_label_validity(gt,sparse,rec,labels["sparse"]["sha256"],observations["frame_valid"])
        metric_key="PVE_All_Full_mm"
    else:
        valid=np.ones(errors[next(iter(errors))].shape,bool);metric_key="MVE_mm"
    parity={}
    for label,err in errors.items():
        accepted=read(proof[label]["score"])["framewise"][metric_key];differences=[]
        for t,target in enumerate(accepted):
            if target is not None and np.isfinite(target):
                differences.append(abs(float(err[t][valid[t]].mean())-target))
        maximum=max(differences) if differences else None
        assert maximum is not None and maximum<1e-5,("Display root/topology differs",label,maximum)
        parity[label]=dict(metric=metric_key,max_framewise_difference_mm=maximum)
    paths=case["bindings"].get("rgb_paths",[str(x) for x in obs.rgb_paths])
    assert len(paths)==n
    D=load_mask(case["bindings"]["deployment_mask"]["path"]) if case["dataset"]=="bedlam" else None
    if case["dataset"]=="bedlam":
        assert np.array_equal(gt["frame_ids"],baseline["frame_ids"]);source_ids=obs.frame_ids.numpy()
    else:
        manifest=read(case["bindings"]["input_manifest"]["path"]);source_ids=np.asarray(manifest["source_frame_ids"])
        assert np.array_equal(source_ids,gt["source_frame_ids"])
        assert np.array_equal(baseline["frame_ids"],source_ids) or np.array_equal(baseline["frame_ids"],np.arange(n))
    boundaries=set([0,n//2,n-1])
    if D is not None:
        active=D.reshape(n,-1).any(1)
        for edge in np.flatnonzero(active[1:]!=active[:-1])+1:
            boundaries.update(int(np.clip(edge+d,0,n-1)) for d in [-1,0,1])
    ordered=sorted(set(np.linspace(0,n-1,12).round().astype(int).tolist()))
    requested=boundaries|set(ordered);middle=n//2
    if D is not None and D.reshape(n,-1).any():
        active=np.flatnonzero(D.reshape(n,-1).any(1));middle=int(active[len(active)//2])
    viewframes=sorted(set([0,middle,n-1]));requested.update(viewframes)
    width,height=map(int,obs.image_size[0].numpy()) if obs.image_size.ndim==2 else map(int,obs.image_size.numpy())
    # One display crop for all methods and all times, from the complete legal projected union.
    all_vertices=[gt["vertices_world"]]+[x["vertices_world"] for x in data.values()]
    lo=np.array([width,height],float);hi=np.zeros(2)
    for v in all_vertices:
        camera=np.einsum("tij,tnj->tni",baseline["T_camera_from_world"][:,:3,:3],v)+baseline["T_camera_from_world"][:,None,:3,3]
        hom=np.einsum("tij,tnj->tni",baseline["K"],camera);uv=hom[...,:2]/np.maximum(hom[...,2:3],1e-12)
        legal=np.isfinite(uv).all(-1)&(camera[...,2]>.01)&(uv[...,0]>=0)&(uv[...,0]<width)&(uv[...,1]>=0)&(uv[...,1]<height)
        if legal.any():lo=np.minimum(lo,uv[legal].min(0));hi=np.maximum(hi,uv[legal].max(0))
    if (hi<=lo).any():crop=(0,0,width,height)
    else:
        pad=np.maximum((hi-lo)*.12,15);crop=(int(max(0,np.floor(lo[0]-pad[0]))),int(max(0,np.floor(lo[1]-pad[1]))),
               int(min(width,np.ceil(hi[0]+pad[0]))),int(min(height,np.ceil(hi[1]+pad[1]))))
    renderer=Perspective();pages={};raws={};source_proof=[];timeline=[]
    fps=float(1/np.median(np.diff(baseline["timestamps"])));video=dest/"paired.mp4"
    encoder=Encoder(video,1500,300,fps,dest/"encode.log")
    sequence=range(min(3,n)) if smoke else range(n)
    for t in sequence:
        raw=cv2.imread(str(paths[t]));assert raw is not None
        raw=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB);assert raw.shape[:2]==(height,width)
        if D is not None:raw[D[t]]=0
        K=baseline["K"][t];T=baseline["T_camera_from_world"][t]
        # Native full-resolution camera, then identical display cropping.
        x0,y0,x1,y1=crop
        scale=min(1.,700/max(width,height));iw,ih=round(width*scale),round(height*scale)
        Ks=np.diag([iw/width,ih/height,1.])@K
        resized=cv2.resize(raw,(iw,ih));a,b,c,d=[round(crop[0]*iw/width),round(crop[1]*ih/height),round(crop[2]*iw/width),round(crop[3]*ih/height)]
        tiles=[picture(resized[b:d,a:c],f"Input | source {int(source_ids[t])}")]
        for label,x in list(data.items())+[("GT",dict(vertices_world=gt["vertices_world"],faces=gt["faces"]))]:
            camera=x["vertices_world"][t]@T[:3,:3].T+T[:3,3]
            mesh,mask=renderer.render(camera,x["faces"],Ks,iw,ih)
            overlay=compose(resized,mesh,mask,.72)
            tiles.append(picture(overlay[b:d,a:c],label))
        page=Image.new("RGB",(1500,300),(247,249,252))
        for j,im in enumerate(tiles):page.paste(im,(j*300,30))
        text(page,(12,6),f"{bone.upper()} | {name} | local frame {t}",16)
        encoder.push(page)
        if t in requested:pages[t]=page;raws[t]=raw
        source_proof.append(dict(local_frame=t,source_frame_id=int(source_ids[t]),path=str(paths[t]),sha256=sha(paths[t]),
                                 deployment_rgb_sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
        timeline.append(bool(D[t].any()) if D is not None else None)
    encoder.close()
    if smoke:boundaries=set(pages);ordered=sorted(pages);viewframes=sorted(pages)
    sheets=contacts(pages,sorted(boundaries),dest,"boundary",f"{bone.upper()} / {name} / occlusion boundaries")
    sheets+=contacts(pages,ordered,dest,"ordered",f"{bone.upper()} / {name} / uniformly sampled ordered frames")
    lib=orthographic_library(OUT/"visualization/lib")
    # First-camera-relative front and side views; the display rotation is common.
    R=baseline["T_camera_from_world"][0,:3,:3]
    display=[truth]+list(predicted.values());views=[]
    for angle in [0,np.pi/2]:
        yaw=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
        views.append([v@R.T@np.diag([1,-1,-1])@yaw.T for v in display])
    maxx=max(float(np.abs(v[:,:,0]).max()) for vs in views for v in vs)
    maxy=max(float(np.abs(v[:,:,1]).max()) for vs in views for v in vs)
    ymag=max(maxx,maxy)*1.10
    ortho=Renderer(lib,300,300,(0.,0.),ymag)
    world=Image.new("RGB",(1200,78+len(viewframes)*640),(247,249,252))
    text(world,(10,8),"Root-centered shared front/side camera | white prediction, cyan paired GT",20)
    text(world,(10,38),"Common metric scale; first-camera rotation only; no per-method pose/scale fit.",17)
    clipping=0
    names=["GT"]+list(predicted)
    for row,t in enumerate(viewframes):
        for vi in range(2):
            gim,clip=ortho.render(views[vi][0][t],gt["faces"]);garr=np.asarray(gim);gtmask=np.any(garr!=np.array([244,246,248]),axis=-1)
            for col,label in enumerate(names):
                arr,clip=ortho.render(views[vi][col][t],gt["faces"]);arr=np.asarray(arr).copy();clipping+=int(clip)
                if col:
                    arr[gtmask]=np.rint(arr[gtmask]*.80+np.array([45,222,224])*.20).astype(np.uint8)
                    edge=cv2.morphologyEx(gtmask.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0
                    arr[edge]=[40,190,210]
                world.paste(picture(arr,f"{label} | {'Front' if vi==0 else 'Side'} | f{t}",300,320),(col*300,78+row*640+vi*320))
    wp=dest/"world_front_side.jpg";world.save(wp,quality=94);sheets.append(dict(path=str(wp),sha256=sha(wp),frames=viewframes,kind="world"))
    heat=Image.new("RGB",(900,70+len(viewframes)*300),(247,249,252))
    text(heat,(10,8),"GT surface error reduction (mm): green +5 / gray 0 / red -5; clipped color scale",18)
    text(heat,(10,38),"Per-vertex error vs Frozen, after the same metric pelvis subtraction; X-ray display.",16)
    labels=list(data)
    for row,t in enumerate(viewframes):
        raw=raws[t];K=baseline["K"][t];T=baseline["T_camera_from_world"][t]
        camera=gt["vertices_world"][t]@T[:3,:3].T+T[:3,3];hom=camera@K.T;uv=hom[:,:2]/np.maximum(hom[:,2:],1e-12)
        for col,label in enumerate(labels):
            gain=errors[labels[0]][t]-errors[label][t]
            canvas=raw.copy()
            for j in range(0,len(uv),4):
                x,y=uv[j]
                if camera[j,2]>.01 and np.isfinite([x,y]).all() and 0<=x<width and 0<=y<height:
                    amount=min(1.,abs(float(gain[j]))/5.);color=np.array([155.,155.,155.])*(1-amount)+np.array([20,180,70] if gain[j]>=0 else [220,35,40])*amount
                    cv2.circle(canvas,(int(np.floor(x)),int(np.floor(y))),2,tuple(map(int,color)),-1)
            x0,y0,x1,y1=crop;heat.paste(picture(canvas[y0:y1,x0:x1],f"{label} | frame {t}",300,300),(col*300,70+row*300))
    hp=dest/"gt_error_gain.jpg";heat.save(hp,quality=94);sheets.append(dict(path=str(hp),sha256=sha(hp),frames=viewframes,kind="gt_error_gain"))
    cap=cv2.VideoCapture(str(video));decoded=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        assert frame.shape[:2]==(300,1500);decoded+=1
    cap.release();assert decoded==len(sequence)
    value=dict(schema="paper_actual_mesh_media_v1",complete=True,approved=False,actual_image_inspection=False,continuous_playback=False,
               full_decode_verified=True,decoded_frames=decoded,original_frames=n,smoke=smoke,source_frames=source_proof,
               sheets=sheets,video=dict(path=str(video),sha256=sha(video),fps=fps,frames=decoded),timeline=timeline,
               boundaries=sorted(boundaries),ordered_sample=ordered,metric_reproduction=parity,world_display_clipped_cells=clipping,seconds=time.monotonic()-start,
               binding=dict(exporter_sha256=sha(__file__),case_sha256=sha(case_path),predictions=proof,
                 orthographic_source_sha256=sha(ROOT/"scripts/motion_demo_raster.cpp"),perspective_source_sha256=sha(ROOT/"scripts/motion_overlay_raster.cpp"),
                 common_display_crop=list(crop),root_centering="Internal Full->595 pelvis for BEDLAM; public SMPL hip midpoint for EMDB",
                 candidate=candidate,labels_used_only_for_offline_visualization=True,GPU_used=False))
    write(mp,value);return value

def main():
    p=argparse.ArgumentParser();p.add_argument("--backbone",required=True,choices=["duomo","genmo"]);p.add_argument("--case",required=True)
    p.add_argument("--candidate",default="meta_s11_n2_default");p.add_argument("--output",type=Path);p.add_argument("--smoke",action="store_true")
    a=p.parse_args();v=render_case(a.backbone,a.case,a.candidate,a.output,a.smoke);print(json.dumps(dict(complete=v["complete"],sheets=len(v["sheets"]),frames=v["decoded_frames"],approved=False)))
if __name__=="__main__":main()

