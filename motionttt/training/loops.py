"""Differentiable episode objectives; accumulation is managed by the caller."""
from dataclasses import dataclass
import math
import torch
from motionttt.losses.observation_recovery import self_supervised_loss, RecoveryLossConfig, InvalidRecoveryTask
from motionttt.losses.motion_supervision import supervised_motion_loss, query_3d_loss, SupervisionConfig
from motionttt.models.fast_weights import functional_update


@dataclass(frozen=True)
class TrainingConfig:
    inner_steps: int = 1
    inner_lr: float = 0.1
    query_weight: float = 0.25
    grad_clip: float = 1.0

    def validate(self):
        if self.inner_steps < 1 or not math.isfinite(self.inner_lr) or self.inner_lr <= 0 or not math.isfinite(self.query_weight) or self.query_weight < 0 or not math.isfinite(self.grad_clip) or self.grad_clip <= 0:
            raise ValueError("Invalid training configuration")


def _stats(breakdown, prefix):
    return {prefix + k: float(v.detach()) for k,v in breakdown.terms.items()}


def warmup_objective(episode, model, supervision=None):
    if episode.labels is None:
        raise ValueError("Offline warm-up requires separate 3D labels")
    prediction=model(episode.final_task, W=model.initial_fast_weights())
    loss=supervised_motion_loss(prediction,episode.labels,episode.H,episode.O,
                               episode.targets,supervision or SupervisionConfig())
    return loss.total,_stats(loss,"outer/")


def meta_objective(episode, model, config=None, recovery=None, supervision=None):
    if episode.labels is None:
        raise ValueError("Offline meta-training requires separate 3D labels")
    config=config or TrainingConfig();config.validate()
    recovery=recovery or RecoveryLossConfig();supervision=supervision or SupervisionConfig()
    W0=model.initial_fast_weights()
    W={name:value.clone() for name,value in W0.items()}
    stats={"inner/fallback":0.,"inner/completed_steps":0.,
           **{"inner/step_"+str(i+1):0. for i in range(config.inner_steps)}}
    if not episode.support:
        raise ValueError("Meta-training requires recovery tasks")
    try:
        for step in range(config.inner_steps):
            losses=[self_supervised_loss(model(recovery_task.task,W=W),episode.targets,
                      episode.A,recovery_task.target_mask,W,W0,recovery)
                    for recovery_task in episode.support]
            loss=torch.stack([item.total for item in losses]).mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite inner objective")
            W=functional_update(loss,W,config.inner_lr,create_graph=True,
                                grad_clip=config.grad_clip,detach=False)
            stats["inner/step_"+str(step+1)]=float(loss.detach())
            stats["inner/completed_steps"]=float(step+1)
    except InvalidRecoveryTask:
        # Match inference: invalid fixed-evidence projection rejects this episode's
        # adaptation. Labels are used only by the offline outer static objective.
        final=model(episode.final_task,W=W0)
        outer=supervised_motion_loss(final,episode.labels,episode.H,episode.O,
                                    episode.targets,supervision)
        stats.update(_stats(outer,"outer/"))
        stats.update({"inner/fallback":1.,"query/centered_mesh":0.,
                      "query/world_mesh":0.,"outer/total":float(outer.total.detach())})
        return outer.total,stats
    final=model(episode.final_task,W=W)
    query=model(episode.query_task,W=W)
    outer=supervised_motion_loss(final,episode.labels,episode.H,episode.O,
                                episode.targets,supervision)
    reserved=query_3d_loss(query,episode.labels,episode.V,supervision)
    total=outer.total+config.query_weight*reserved.total
    stats.update(_stats(outer,"outer/"))
    stats.update(_stats(reserved,"query/"))
    stats["outer/total"]=float(total.detach())
    return total,stats
