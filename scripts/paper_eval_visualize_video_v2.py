"""Video-backed case rendering; the sealed legacy drawing math is reused verbatim."""
import argparse,hashlib,json,sys,time,subprocess
from fractions import Fraction
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from paper_eval_visualize import (ROOT,OUT,text,picture,orthographic_library,load_predictions,
    geometry,contacts,Perspective,compose,Encoder,Renderer,load_observation_bundle,load_mask,metrics,read,write,sha)
LEGACY_RENDERER_SHA="b1d3c8503fd00af0cbc55c9ca3821f719bf6870b95632e289a5872b1105b0edb"

class VideoFrames:
    """Decode the complete source while selecting the immutable sample indices.

    The legacy actual_frame_count in sealed fresh cases is the selected sample
    length, not the total number of frames in the underlying source MP4.
    """
    def __init__(self,record):
        assert record["frame_ids_are_video_not_motion_indices"] is True
        self.path=Path(record["path"]);assert sha(self.path)==record["sha256"],"Source video changed"
        ids=np.asarray(record["source_frame_ids"])
        assert ids.ndim==1 and len(ids) and ids.dtype.kind in "iu" and ids.min()>=0
        assert np.all(np.diff(ids)>0),"Source video indices must be strictly increasing"
        self.ids=ids.astype(np.int64);self.times=np.asarray(record["source_timestamps"],np.float64)
        assert self.times.shape==self.ids.shape and np.isfinite(self.times).all() and np.all(np.diff(self.times)>0)
        assert record["actual_frame_count"]==len(self.ids),"Legacy count must equal selected sample length"
        self.record=record;self.frames={};selected=set(self.ids.tolist())
        command=["ffprobe","-v","error","-select_streams","v:0","-show_streams","-show_frames","-show_entries","stream=time_base,nb_frames:frame=best_effort_timestamp","-of","json",str(self.path)]
        result=subprocess.run(command,capture_output=True,text=True)
        assert result.returncode==0,result.stderr
        probe=json.loads(result.stdout);assert len(probe["streams"])==1
        base=Fraction(probe["streams"][0]["time_base"]);assert base>0
        timestamps=np.asarray([int(x["best_effort_timestamp"]) for x in probe["frames"]],np.int64)
        assert len(timestamps) and np.all(np.diff(timestamps)>0),"Invalid source timestamp order"
        if probe["streams"][0].get("nb_frames") not in [None,"N/A"]:
            assert int(probe["streams"][0]["nb_frames"])==len(timestamps)
        assert int(self.ids.max())<len(timestamps),"Selected source frame is outside video"
        selected_pts=timestamps[self.ids]
        pts_times=np.asarray([float(int(x)*base) for x in selected_pts],np.float64)
        relative_error=float(np.max(np.abs((pts_times-pts_times[0])-(self.times-self.times[0]))))
        assert relative_error<=1e-8,("Source PTS differs from sealed sample timestamps",relative_error)
        cap=cv2.VideoCapture(str(self.path));assert cap.isOpened()
        declared=round(cap.get(cv2.CAP_PROP_FRAME_COUNT));assert declared==len(timestamps)
        counter=0
        while True:
            ok,frame=cap.read()
            if not ok:break
            assert list(frame.shape)==record["decoded_frame_shape"]
            if counter in selected:self.frames[counter]=frame.copy()
            counter+=1
        cap.release()
        assert counter==len(timestamps) and set(self.frames)==selected,"Incomplete source-video decode or sample selection"
        self.refs=[str(self.path)+"#video_frame="+str(int(x)) for x in self.ids]
        self.hashes=[];stack=hashlib.sha256()
        for index in self.ids:
            rgb=np.ascontiguousarray(cv2.cvtColor(self.frames[int(index)],cv2.COLOR_BGR2RGB))
            self.hashes.append(hashlib.sha256(rgb.tobytes()).hexdigest());stack.update(rgb.tobytes())
        self.decode_proof=dict(schema="source_video_selected_sample_decode_v2",source_video_sha256=record["sha256"],decoded_total_source_frames=counter,
            ffprobe_frames=len(timestamps),opencv_declared_total_frames=declared,selected_sample_frames=len(self.ids),selected_video_frame_ids=self.ids.tolist(),
            legacy_actual_frame_count=record["actual_frame_count"],legacy_actual_frame_count_semantics="Selected sample frame count, not total source-video frame count",
            decoded_frame_shape=record["decoded_frame_shape"],ffprobe_time_base=str(base),selected_best_effort_timestamp_int=selected_pts.tolist(),
            ffprobe_relative_timestamp_max_error_seconds=relative_error,selected_RGB_frame_sha256=self.hashes,selected_RGB_pixel_stack_sha256=stack.hexdigest(),
            complete_source_video_decoded=True,all_selected_indices_covered=True,source_and_sample_timestamps_unchanged=True,ffprobe_command=command)
    def bgr(self,t):return self.frames[int(self.ids[t])].copy()
    def frame_sha(self,t):return self.hashes[t]

def render_case_video(bone,name,candidate="meta_s11_n2_default",output=None,smoke=False,case_path=None):
    case_path=Path(case_path);case=read(case_path);assert case["name"]==name
    dest=Path(output) if output else OUT/"visualization"/bone/name
    dest.mkdir(parents=True,exist_ok=True);mp=dest/"export.json"
    if mp.exists():
        value=read(mp)
        assert value["binding"]["exporter_sha256"]==sha(__file__),"Unapproved video renderer source"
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
    video_source=VideoFrames(case["bindings"]["source_rgb_video"]);paths=video_source.refs
    assert np.allclose(video_source.times-video_source.times[0],baseline["timestamps"]-baseline["timestamps"][0],atol=1e-8,rtol=0)
    assert len(paths)==n
    D=load_mask(case["bindings"]["deployment_mask"]["path"]) if case["dataset"]=="bedlam" else None
    if case["dataset"]=="bedlam":
        assert np.array_equal(gt["frame_ids"],baseline["frame_ids"]);source_ids=video_source.ids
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
        raw=video_source.bgr(t);assert raw is not None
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
        source_proof.append(dict(local_frame=t,source_frame_id=int(source_ids[t]),path=str(paths[t]),sha256=video_source.frame_sha(t),source_kind="decoded_video_RGB_bytes",source_video_sha256=video_source.record["sha256"],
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
               full_decode_verified=True,decoded_frames=decoded,original_frames=n,smoke=smoke,source_frames=source_proof,source_video_decode=video_source.decode_proof,
               sheets=sheets,video=dict(path=str(video),sha256=sha(video),fps=fps,frames=decoded),timeline=timeline,
               boundaries=sorted(boundaries),ordered_sample=ordered,metric_reproduction=parity,world_display_clipped_cells=clipping,seconds=time.monotonic()-start,
               binding=dict(exporter_sha256=sha(__file__),legacy_renderer_sha256=LEGACY_RENDERER_SHA,source_rgb_video=video_source.record,case_sha256=sha(case_path),predictions=proof,
                 orthographic_source_sha256=sha(ROOT/"scripts/motion_demo_raster.cpp"),perspective_source_sha256=sha(ROOT/"scripts/motion_overlay_raster.cpp"),
                 common_display_crop=list(crop),root_centering="Internal Full->595 pelvis for BEDLAM; public SMPL hip midpoint for EMDB",
                 candidate=candidate,labels_used_only_for_offline_visualization=True,GPU_used=False))
    write(mp,value);return value

def main():
    p=argparse.ArgumentParser();p.add_argument("--case-json",required=True,type=Path)
    p.add_argument("--backbone",choices=["duomo","genmo"]);p.add_argument("--candidate",default="meta_s11_n2_default")
    p.add_argument("--output",type=Path);p.add_argument("--smoke",action="store_true");p.add_argument("--check-source",action="store_true")
    a=p.parse_args();assert sha(ROOT/"scripts/paper_eval_visualize.py")==LEGACY_RENDERER_SHA
    c=read(a.case_json)
    if a.check_source:
        v=VideoFrames(c["bindings"]["source_rgb_video"])
        out=OUT/"preflight/video_renderer_io";out.mkdir(parents=True,exist_ok=True)
        write(out/(c["name"]+".json"),dict(passed=True,source_video=v.record,selected_frames=len(v.ids),
              raw_RGB_frame_sha256=v.hashes,source_video_decode=v.decode_proof,GT_loaded=False,GPU_used=False,source_sha256=sha(__file__)))
        print(json.dumps(dict(passed=True,frames=len(v.ids),GT_loaded=False)));return
    assert a.backbone is not None
    v=render_case_video(a.backbone,c["name"],a.candidate,a.output,a.smoke,a.case_json)
    print(json.dumps(dict(complete=v["complete"],sheets=len(v["sheets"]),frames=v["decoded_frames"],approved=False)))
if __name__=="__main__":main()
