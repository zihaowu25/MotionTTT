"""Reset, update, independently check, and select fast state per video."""
from dataclasses import dataclass, field
import math,time
import torch
from motionttt.models.fast_weights import clone_fast_weights, functional_update, relative_weight_distance
from motionttt.losses.observation_recovery import self_supervised_loss, RecoveryLossConfig, observation_recovery_score, InvalidRecoveryTask
from motionttt.contracts import Episode, MotionPrediction


@dataclass(frozen=True)
class AdaptationConfig:
    test_steps: int = 3
    test_lr: float = 0.1
    task_batch_size: int = 4
    grad_clip: float = 1.0
    improvement_threshold: float = 1e-6
    check_steps: tuple[int,...] = (1,3)

    def validate(self):
        if self.test_steps < 0 or not math.isfinite(self.test_lr) or self.test_lr <= 0 or self.task_batch_size < 1 or not math.isfinite(self.grad_clip) or self.grad_clip <= 0:
            raise ValueError("Invalid adaptation configuration")
        if not math.isfinite(self.improvement_threshold) or self.improvement_threshold < 0:
            raise ValueError("Improvement threshold must be nonnegative")
        if any(s<1 or s>self.test_steps for s in self.check_steps):
            raise ValueError("Check steps must lie inside the update budget")


@dataclass
class AdaptationResult:
    prediction: MotionPrediction
    selected_step: int
    fallback: bool
    initial_score: float | None
    best_score: float | None
    trace: list[dict] = field(default_factory=list)
    seconds: float = 0.0
    reason: str = ""


def static_prediction(model,task):
    """Use exactly the same frozen parameter path as test-time W0 fallback."""
    training=model.training
    flags={name:p.requires_grad for name,p in model.named_parameters()}
    model.eval()
    for p in model.parameters():p.requires_grad_(False)
    try:
        with torch.no_grad():
            return model(task,W=model.initial_fast_weights(detach=True)).detached()
    finally:
        for name,p in model.named_parameters():p.requires_grad_(flags[name])
        model.train(training)


def score_check(prediction,targets,mask,config=None):
    try:
        score=observation_recovery_score(prediction,targets,mask,config)
        return float(score.total.detach())
    except InvalidRecoveryTask:
        return math.inf


def adapt_episode(episode:Episode,model,config=None,recovery=None):
    """Never consume episode.labels, including during selection and fallback."""
    config=config or AdaptationConfig();config.validate()
    recovery=recovery or RecoveryLossConfig()
    started=time.perf_counter()
    training=model.training
    flags={name:p.requires_grad for name,p in model.named_parameters()}
    model.eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    trace=[];reason="no_independent_improvement"
    try:
        W0=model.initial_fast_weights(detach=True)
        W=clone_fast_weights(W0,detach=True,requires_grad=True)
        best=clone_fast_weights(W0,detach=True)
        with torch.no_grad():
            initial_prediction=model(episode.query_task,W=best)
            initial=score_check(initial_prediction,episode.targets,episode.V,recovery)
        best_score=initial;selected=0
        eligible=bool(episode.V.any()) and bool(episode.A.any()) and bool(episode.support)
        if not eligible:reason="insufficient_independent_observations"
        elif not math.isfinite(initial):reason="invalid_initial_check"
        elif config.test_steps==0:reason="static_requested"
        else:
            for step in range(1,config.test_steps+1):
                start=((step-1)*config.task_batch_size)%len(episode.support)
                tasks=[episode.support[(start+i)%len(episode.support)]
                       for i in range(min(config.task_batch_size,len(episode.support)))]
                try:
                    terms=[self_supervised_loss(model(task.task,W=W),episode.targets,
                              episode.A,task.target_mask,W,W0,recovery)
                           for task in tasks]
                    loss=torch.stack([item.total for item in terms]).mean()
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError("nonfinite_self_loss")
                    update_stats={}
                    W=functional_update(loss,W,config.test_lr,create_graph=False,
                                        grad_clip=config.grad_clip,detach=True,diagnostics=update_stats)
                    if not all(bool(torch.isfinite(w).all()) for w in W.values()):
                        raise FloatingPointError("nonfinite_fast_state")
                    item={"step":step,"self_loss":float(loss.detach()),"check_score":None,
                          **update_stats,"relative_weight_distance":float(relative_weight_distance(W,W0).detach())}
                    if step in config.check_steps:
                        with torch.no_grad():
                            score=score_check(model(episode.query_task,W=W),episode.targets,episode.V,recovery)
                        item["check_score"]=score if math.isfinite(score) else None
                        if math.isfinite(score) and score<best_score-config.improvement_threshold:
                            best=clone_fast_weights(W,detach=True);best_score=score;selected=step
                            reason="independent_check_improved"
                    trace.append(item)
                except (FloatingPointError,ValueError,RuntimeError) as exc:
                    # Do not hide unrelated implementation/runtime errors.
                    from motionttt.losses.observation_recovery import InvalidRecoveryTask
                    if not isinstance(exc,(FloatingPointError,InvalidRecoveryTask)):
                        raise
                    reason=type(exc).__name__;trace.append({"step":step,"failure":reason});break
        with torch.no_grad():
            output=model(episode.final_task,W=best)
        if not bool(torch.isfinite(output.mesh_world).all()):
            raise FloatingPointError("Nonfinite final motion")
        return AdaptationResult(output,selected,selected==0,
                    initial if math.isfinite(initial) else None,
                    best_score if math.isfinite(best_score) else None,
                    trace,time.perf_counter()-started,reason)
    finally:
        for name,p in model.named_parameters():p.requires_grad_(flags[name])
        model.train(training)
