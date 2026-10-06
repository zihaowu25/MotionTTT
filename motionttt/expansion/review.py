"""Deterministic physical-support contact sheets; never auto-approves images."""
import json,hashlib,dataclasses
from pathlib import Path
import cv2,numpy as np
from .common import *
from .prepare import CELLS
from motionttt.observations.raster_occlusion import load_mask
from motionttt.data.clip_dataset import load_observation_bundle

def export(tracks=None,keys=None,subdirectory="input_visual_audit"):
    destination=OUT/subdirectory
    p=load_plan();cases=p['development'];entries=[]
    for track in tracks or ['oracle_control','observed']:
        for key in (keys or (CELLS if track=='oracle_control' else ['same_matched_near'])):
            for seed in SUPPORT_SEEDS:
                eligible=[]
                for row in sorted(cases,key=lambda x:order(x['job']['source_group']+x['job']['id'])):
                    path=support_dir(row,key,seed,track)/'receipt.json'
                    if path.exists() and json.loads(path.read_text())['status']=='ready':eligible.append(row)
                chosen=[];sources=set()
                for row in eligible:
                    source=row['job']['source_group']
                    if source not in sources:chosen.append(row);sources.add(source)
                    if len(chosen)==3:break
                tiles=[];bound=[]
                for row in chosen:
                    receipt=support_dir(row,key,seed,track)/'receipt.json';r=json.loads(receipt.read_text());obs=load_observation_bundle(row['job']['row']['observations']);D=load_mask(Path(row['bank']).parent/'deployment.npz')
                    for i,s in enumerate(r['supports']):
                        S=load_mask(s['path']);first,stop=s['first_frame'],s['stop_frame']
                        for frame in [first,(first+stop-1)//2,stop-1]:
                            image=cv2.imread(obs.rgb_paths[frame]);image[D[frame]|S[frame]]=0
                            image=cv2.resize(image,(280,220));panel=np.full((260,280,3),245,np.uint8);panel[40:]=image
                            for line,text in enumerate([f'{track} {key} seed{seed}',f'{row["job"]["part"]} support{i} f{frame} purity{s["reliable_target_purity"]:.2f}']):cv2.putText(panel,text,(4,14+16*line),cv2.FONT_HERSHEY_SIMPLEX,.34,(10,10,10),1)
                            tiles.append(panel)
                    bound.append({'id':row['job']['id'],'receipt_sha256':sha256_file(receipt)})
                if not tiles:
                    entries.append({'track':track,'key':key,'seed':seed,'ready_cases':0,'no_image_reason':'no legal support'});continue
                while len(tiles)%6:tiles.append(np.full_like(tiles[0],245))
                sheet=np.concatenate([np.concatenate(tiles[i:i+6],axis=1) for i in range(0,len(tiles),6)],axis=0)
                path=destination/f'{track}_{key}_{seed}.jpg';path.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(path),sheet)
                entries.append({'track':track,'key':key,'seed':seed,'path':str(path),'sha256':sha256_file(path),'cases':bound,'ready_cases':len(eligible)})
    write(destination/'export.json',{'plan_sha256':sha256_file(OUT/'plan.json'),'approved':False,'actual_image_inspection':False,'sheets':entries,'scope':'3 SHA-selected ready development sources per policy and seed; original D plus fresh support S pixels'})
    print('exported input sheets',sum('path' in x for x in entries),flush=True)
