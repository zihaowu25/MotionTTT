"""Fresh support correspondence overlays for actual input inspection."""
import json,cv2,numpy as np
from pathlib import Path
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.observations.raster_occlusion import load_mask
from .common import *

def export(subdirectory='observed_v2_audit'):
    base=json.loads((OUT/subdirectory/'export.json').read_text());p=load_plan();rows={r['job']['id']:r for r in p['development']};entries=[]
    for sheet in base['sheets']:
        if 'path' not in sheet:continue
        tiles=[]
        for case in sheet['cases']:
            row=rows[case['id']];ep,_,receipt=support_inputs(row,sheet['key'],sheet['seed'],sheet['track'],device='cpu');obs=load_observation_bundle(row['job']['row']['observations']);D=load_mask(Path(row['bank']).parent/'deployment.npz')
            for i,s in enumerate(receipt['supports']):
                S=load_mask(s['path']);first,stop=s['first_frame'],s['stop_frame'];context=ep.support[i].task.context
                for frame in [first,(first+stop-1)//2,stop-1]:
                    image=cv2.imread(obs.rgb_paths[frame]);image[D[frame]|S[frame]]=0;valid=(context.allowed[frame]&(context.confidence[frame]>0)).cpu().numpy();uv=context.uv[frame].cpu().numpy()
                    for xy in uv[valid]:
                        point=tuple(np.round(xy).astype(int));cv2.circle(image,point,2,(0,255,0),-1)
                    height,width=image.shape[:2];scale=min(420/width,330/height);resized=cv2.resize(image,(round(width*scale),round(height*scale)));canvas=np.full((330,420,3),225,np.uint8);dy=(330-resized.shape[0])//2;dx=(420-resized.shape[1])//2;canvas[dy:dy+resized.shape[0],dx:dx+resized.shape[1]]=resized;panel=np.full((375,420,3),245,np.uint8);panel[45:]=canvas
                    for n,line in enumerate([f'{sheet["track"]} {sheet["key"]} seed{sheet["seed"]}',f'source frame {int(obs.frame_ids[frame])} t={float(obs.timestamps[frame]):.3f}s allowed2D={int(valid.sum())}']):cv2.putText(panel,line,(4,16+18*n),cv2.FONT_HERSHEY_SIMPLEX,.42,(10,10,10),1)
                    tiles.append(panel)
        while len(tiles)%6:tiles.append(np.full_like(tiles[0],245))
        if not tiles:continue
        image=np.concatenate([np.concatenate(tiles[i:i+6],1) for i in range(0,len(tiles),6)],0);path=OUT/subdirectory/(Path(sheet['path']).stem+'_fresh_uv.jpg');cv2.imwrite(str(path),image)
        entries.append({'path':str(path),'sha256':sha256_file(path),'base_sheet_sha256':sheet['sha256'],'cases':sheet['cases']})
    write(OUT/subdirectory/'fresh_uv_export.json',{'plan_sha256':sha256_file(OUT/'plan.json'),'base_export_sha256':sha256_file(OUT/subdirectory/'export.json'),'sheets':entries,'scope':'green=actual permitted positive-confidence fresh frontend UV on physically masked RGB; no 3D labels','approved':False})
