"""Closed frozen episodes for resident training; learned encoder states are never cached."""
from dataclasses import fields
from motionttt.paths import rebase_dataset_references
from pathlib import Path
import os,torch,json
from motionttt.contracts import PermittedContext,MotionProposal,MaskedTask,RecoveryTargets,RecoveryTask,Episode

def tensors(record):
 return {f.name:None if getattr(record,f.name) is None else getattr(record,f.name).detach().cpu().clone() for f in fields(record)}
def task_state(task):
 return {'proposal':tensors(task.proposal),'context':tensors(task.context),'cache_key':task.cache_key,'protocol':task.protocol}
def restore_task(state):
 return MaskedTask(MotionProposal(**state['proposal']),PermittedContext(**state['context']),state['cache_key'],state['protocol']).validate()
def save_episode_bank(path,episode,metadata):
 if episode.labels is not None:raise ValueError('Offline body labels must remain outside episode banks')
 metadata=json.loads(json.dumps(metadata,sort_keys=True,allow_nan=False))
 episode.validate();state={'schema_version':1,'contains_labels':False,'learned_encoder_outputs_cached':False,'metadata':metadata,
  'support':[{'task':task_state(x.task),'target_mask':x.target_mask.detach().cpu().clone()} for x in episode.support],
  'query':task_state(episode.query_task),'final':task_state(episode.final_task),'targets':tensors(episode.targets),
  **{key:getattr(episode,key).detach().cpu().clone() for key in ['H','O','V']}}
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.partial');torch.save(state,tmp);os.replace(tmp,p)
def load_episode_bank(path,device='cpu',expected_metadata=None):
 state=torch.load(path,map_location='cpu',weights_only=True)
 state['metadata']=rebase_dataset_references(state['metadata'])
 if expected_metadata is not None:expected_metadata=rebase_dataset_references(expected_metadata)
 if state.get('schema_version')!=1 or state.get('contains_labels') is not False or state.get('learned_encoder_outputs_cached') is not False:raise ValueError('Unapproved episode bank')
 if expected_metadata is not None and json.loads(json.dumps(state['metadata'],sort_keys=True,allow_nan=False))!=json.loads(json.dumps(expected_metadata,sort_keys=True,allow_nan=False)):raise ValueError('Episode provenance mismatch')
 episode=Episode([RecoveryTask(restore_task(x['task']),x['target_mask']) for x in state['support']],restore_task(state['query']),restore_task(state['final']),RecoveryTargets(**state['targets']),state['H'],state['O'],state['V'],None).validate()
 return episode.to(device),state['metadata']
