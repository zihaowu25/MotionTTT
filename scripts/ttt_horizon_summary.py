"""Aggregate the fixed long-update panel without using labels in online workers.

The coordinator calls summarize(run). This module reads sealed metric JSON and
online receipts only; it never loads a fast weight or a prediction NPZ.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / 'assets/runs/ttt_horizon_v1'
REPORT_NAME = '081_20261027_ttt_update_horizon_diagnosis.md'
BOOTSTRAP_SEED = 20261027
BOOTSTRAP_DRAWS = 10000
MAIN = {'bedlam': 'PVE_H_Full_mm', 'emdb': 'MVE_mm'}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(8 << 20), b''):
            h.update(data)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def fixed_mean(values):
    """Do not silently turn an incomplete fixed panel into a smaller panel."""
    return float(np.mean(values)) if values and all(finite(x) for x in values) else None


def group_values(cases, records, key, transform=None):
    groups = defaultdict(list)
    for case in cases:
        value = records[case['name']]['metrics'].get(key)
        if transform:
            value = transform(case, value)
        group = case['source_group'] if case['dataset'] == 'bedlam' else case['subject']
        groups[group].append(value)
    return {g: fixed_mean(v) for g, v in sorted(groups.items())}


def bootstrap_ci(values):
    values = list(values)
    if not values or not all(finite(x) for x in values):
        return None
    x = np.asarray(values, float)
    index = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(x), (BOOTSTRAP_DRAWS, len(x)))
    return [float(v) for v in np.quantile(x[index].mean(1), [.025, .975])]


def weighted_tail(cases, values):
    counts = defaultdict(int)
    for c in cases:
        counts[c['source_group'] if c['dataset'] == 'bedlam' else c['subject']] += 1
    if not all(finite(values[c['name']]) for c in cases):
        return dict(p90_mm=None, p95_mm=None, max_mm=None)
    pairs = sorted((float(values[c['name']]), 1/(len(counts)*counts[c['source_group'] if c['dataset'] == 'bedlam' else c['subject']])) for c in cases)
    x = np.asarray([p[0] for p in pairs]); w = np.cumsum([p[1] for p in pairs])
    return dict(p90_mm=float(x[min(np.searchsorted(w, .90), len(x)-1)]),
                p95_mm=float(x[min(np.searchsorted(w, .95), len(x)-1)]), max_mm=float(x[-1]))


def domain_rows(cases, per_k, snapshots, traces):
    rows = []
    dataset = cases[0]['dataset']
    key = MAIN[dataset]
    base = per_k[0]
    names = sorted({m for records in per_k.values() for c in cases for m in records[c['name']]['metrics']})
    previous = None
    for k, records in sorted(per_k.items()):
        metrics, gain, delta, cis, gain_cis, wins = {}, {}, {}, {}, {}, {}
        for metric in names:
            groups = group_values(cases, records, metric)
            base_groups = group_values(cases, base, metric)
            metrics[metric] = fixed_mean(list(groups.values()))
            diff = [base_groups[g]-groups[g] if finite(base_groups[g]) and finite(groups[g]) else None for g in groups]
            gain[metric] = fixed_mean(diff)
            delta[metric] = (metrics[metric]-previous['metrics'][metric]
                             if previous and finite(metrics[metric]) and finite(previous['metrics'].get(metric)) else None)
            cis[metric] = bootstrap_ci(groups.values())
            gain_cis[metric] = bootstrap_ci(diff)
            wins[metric] = fixed_mean([float(v > 0) if finite(v) else None for v in diff])
        case_degradation = {c['name']: records[c['name']]['metrics'].get(key)-base[c['name']]['metrics'].get(key)
                            if finite(records[c['name']]['metrics'].get(key)) and finite(base[c['name']]['metrics'].get(key)) else None for c in cases}
        severe = group_values(cases, records, key, lambda c, _: float(case_degradation[c['name']] > 5)
                              if finite(case_degradation[c['name']]) else None)
        fallback = [c['name'] for c in cases
                    if snapshots[k][c['name']].get('status') != 'ready'
                    or records[c['name']].get('prediction_status', 'ready') != 'ready']
        losses, norms, weight_norms, adaptation_seconds, generation_seconds = [], [], [], [], []
        for c in cases:
            trace = [r for r in traces[c['name']].get('rows', []) if r.get('step', 0) <= k]
            last = trace[-1] if trace else {}
            losses.append(last.get('loss', last.get('support_loss', 0. if k == 0 else None)))
            norms.append(last.get('gradient_norm', 0. if k == 0 else None))
            weight_norms.append(last.get('weight_norm', 0. if k == 0 else None))
            adaptation_seconds.append(sum(float(r.get('seconds', 0.)) for r in trace))
            generation_seconds.append(snapshots[k][c['name']].get('seconds'))
        missing = {metric: [c['name'] for c in cases if not finite(records[c['name']]['metrics'].get(metric))]
                   for metric in names if not finite(metrics[metric])}
        row = dict(K=k, metrics=metrics, gain_vs_k0=gain, delta_vs_previous=delta,
                   metric_ci95=cis, gain_ci95=gain_cis, win_rate=wins.get(key), win_rates=wins,
                   severe_degradation_rate=fixed_mean(list(severe.values())),
                   group_count=len(group_values(cases, records, key)), case_count=len(cases),
                   group_key='source_group' if dataset == 'bedlam' else 'subject',
                   fallback_cases=fallback, fallback_count=len(fallback), fixed_denominator=True,
                   NA_cases=missing, degradation_tail=weighted_tail(cases, case_degradation),
                   trace=dict(mean_support_loss=fixed_mean(losses), mean_gradient_norm=fixed_mean(norms),
                              mean_weight_norm=fixed_mean(weight_norms),
                              adaptation_seconds_sum=float(sum(adaptation_seconds)),
                              mean_adaptation_seconds=fixed_mean(adaptation_seconds),
                              generation_seconds_sum=float(sum(x for x in generation_seconds if finite(x))),
                              mean_generation_seconds=fixed_mean(generation_seconds)))
        rows.append(row)
        previous = row
    return rows


def stop_rules(rows, dataset):
    """Confirm the same domain/rule on consecutive K,K+10 checkpoints."""
    if not rows:
        return [], []
    flags = []
    confirms = []
    previous = None
    prior_best = None
    clear0 = rows[0]['metrics'].get('PVE_Clear_Full_mm')
    for row in rows:
        k = row['K']; current = row['metrics'].get(MAIN[dataset])
        tests = dict(mean_regression=bool(k and finite(current) and finite(prior_best) and current-prior_best >= 1),
                     severe_tail=bool(k and finite(row.get('severe_degradation_rate')) and row['severe_degradation_rate'] >= .05))
        if dataset == 'bedlam':
            clear = row['metrics'].get('PVE_Clear_Full_mm')
            tests['clear_regression'] = bool(k and finite(clear) and finite(clear0) and clear-clear0 >= 1)
        flags.append(dict(K=k, flags=tests))
        if previous and previous['K'] == k-10:
            for rule, active in tests.items():
                if active and previous['flags'].get(rule):
                    confirms.append(dict(domain=dataset, rule=rule, first_flag_k=k-10, confirmed_k=k))
        if finite(current):
            prior_best = float(current) if prior_best is None else min(prior_best, float(current))
        previous = flags[-1]
    return flags, confirms


def final_state(last_k, triggers, failures):
    stop = bool(triggers or failures)
    return dict(last_common_k=last_k, stop_extension=stop,
                complete=bool(last_k >= 100 and (stop or last_k >= 1000)),
                first_confirmed_degradation_k=min((t['confirmed_k'] for t in triggers), default=None),
                triggers=triggers, failure_cases=failures,
                termination_reason=('numerical_or_input_failure' if failures else 'confirmed_degradation' if triggers
                                    else 'max_k_1000_without_confirmed_degradation' if last_k >= 1000 else 'continue'))


def model_summary(run, backbone, panel):
    cases = panel['cases']; records = {}; snapshots = {}; traces = {}; failures = []
    for case in cases:
        folder = run / 'predictions' / backbone / case['name']
        traces[case['name']] = read(folder / 'trace.json') if (folder / 'trace.json').exists() else {}
        receipt = read(folder / 'online_receipt.json') if (folder / 'online_receipt.json').exists() else {}
        failure = receipt.get('failure') or traces[case['name']].get('failure')
        if failure is not None:
            failures.append(dict(case=case['name'], reason=failure, cursor=traces[case['name']].get('cursor', receipt.get('step'))))
    common = []
    for k in range(0, 1001, 10):
        rk, sk = {}, {}
        for case in cases:
            metric_path = run / 'evaluation' / backbone / case['name'] / f'k{k:02d}.json'
            snap_path = run / 'predictions' / backbone / case['name'] / f'k{k:02d}.json'
            if not metric_path.exists() or not snap_path.exists():
                break
            metric, snap = read(metric_path), read(snap_path)
            if metric.get('status') != 'ready' or not snap.get('complete'):
                break
            if metric['prediction_sha256'] != snap['prediction_sha256']:
                raise ValueError('Metric/prediction SHA mismatch: ' + str(metric_path))
            if metric.get('backbone') != backbone or metric.get('step') != k or metric.get('case') != case['name']:
                raise ValueError('Metric identity mismatch: ' + str(metric_path))
            case_path = run / 'cases' / (case['name'] + '.json')
            if metric.get('case_sha256') != sha(case_path):
                raise ValueError('Metric case binding mismatch: ' + str(metric_path))
            rk[case['name']], sk[case['name']] = metric, snap
        if len(rk) != len(cases):
            break
        records[k], snapshots[k] = rk, sk
        common.append(k)
    domains = {}; triggers = []
    for dataset in ['bedlam', 'emdb']:
        selected = [c for c in cases if c['dataset'] == dataset]
        rows = domain_rows(selected, records, snapshots, traces) if common else []
        flags, confirmed = stop_rules(rows, dataset)
        triggers.extend(confirmed)
        domains[dataset] = dict(main_metric=MAIN[dataset], rows=rows, stop_flags=flags,
                                case_count=len(selected), group_count=len({c['source_group'] if dataset == 'bedlam' else c['subject'] for c in selected}))
    last = common[-1] if common else -1
    result = dict(**final_state(last, triggers, failures), domains=domains,
                  common_k=common, panel_cases=len(cases), fixed_denominator=True,
                  warning='All K<=100 must finish even when an earlier degradation flag is confirmed.')
    if any(not finite(r['metrics'].get(MAIN[d])) for d in domains for r in domains[d]['rows']):
        result['stop_extension'] = True
        result['termination_reason'] = 'undefined_primary_metric_in_fixed_panel'
        result['complete'] = last >= 100
    return result, records


def csv_write(path, rows):
    keys = sorted({k for row in rows for k in row})
    out = io.StringIO(); writer = csv.DictWriter(out, fieldnames=keys); writer.writeheader(); writer.writerows(rows)
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_name(p.name + '.partial'); q.write_text(out.getvalue()); q.replace(p)


def summarize(run=DEFAULT_RUN):
    run = Path(run).resolve()
    panel = read(run / 'panel.json')
    models, record_sets = {}, {}
    for backbone in ['duomo', 'genmo']:
        models[backbone], record_sets[backbone] = model_summary(run, backbone, panel)
    result = dict(schema_version='ttt_horizon_summary_v1', models=models,
                  complete=all(v['complete'] for v in models.values()), generated_unix=time.time(),
                  panel_sha256=sha(run / 'panel.json'), source_sha256=sha(__file__),
                  protocol=read(run / 'protocol.json') if (run / 'protocol.json').exists() else None,
                  bootstrap=dict(unit='BEDLAM source_group / EMDB subject', draws=BOOTSTRAP_DRAWS,
                                 seed=BOOTSTRAP_SEED, paired_gain=True, interval='percentile95'),
                  visual_review=read(run / 'visual_review_final.json') if (run / 'visual_review_final.json').exists()
                                else dict(status='pending', approved=False, reason='visual_review_final.json is absent'))
    flat, case_rows = [], []
    for backbone, model in models.items():
        for dataset, domain in model['domains'].items():
            for row in domain['rows']:
                item = {k:row[k] for k in ['K','group_count','case_count','win_rate','severe_degradation_rate','fallback_count']}
                item.update(backbone=backbone, dataset=dataset)
                for metric, value in row['metrics'].items():
                    item[metric] = value
                    item['gain_vs_k0__'+metric] = row['gain_vs_k0'][metric]
                    item['delta_vs_previous__'+metric] = row['delta_vs_previous'][metric]
                    for suffix, ci_key in [('metric','metric_ci95'), ('gain','gain_ci95')]:
                        ci = row[ci_key].get(metric)
                        item[suffix+'_ci95_low__'+metric] = ci[0] if ci else None
                        item[suffix+'_ci95_high__'+metric] = ci[1] if ci else None
                item.update({'trace__'+k:v for k,v in row['trace'].items()})
                flat.append(item)
        for k, records in record_sets[backbone].items():
            for case in panel['cases']:
                r = records[case['name']]
                item = dict(backbone=backbone,K=k,case=case['name'],dataset=case['dataset'],
                            source_group=case['source_group'],subject=case['subject'],part=case['part'],
                            prediction_status=r.get('prediction_status','ready'),prediction_sha256=r['prediction_sha256'],
                            case_sha256=r['case_sha256'],fallback_reason=r.get('fallback_reason'))
                item.update(r['metrics']);case_rows.append(item)
    write(run / 'summary.json', result)
    csv_write(run / 'summary.csv', flat)
    csv_write(run / 'case_metrics.csv', case_rows)
    return result


def plots(run, result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder = Path(run)/'plots';folder.mkdir(parents=True,exist_ok=True)
    fig, axes = plt.subplots(2,2,figsize=(11,7), constrained_layout=True)
    tail, tax = plt.subplots(2,2,figsize=(11,7), constrained_layout=True)
    for bi, (backbone, model) in enumerate(result['models'].items()):
        for di, (dataset, domain) in enumerate(model['domains'].items()):
            rows=domain['rows'];ax=axes[bi,di];ta=tax[bi,di];key=domain['main_metric']
            if rows:
                x=np.array([r['K'] for r in rows]);y=np.array([r['metrics'].get(key) if finite(r['metrics'].get(key)) else np.nan for r in rows])
                ax.plot(x,y,'o-',label=key,markersize=3)
                ci=[r['metric_ci95'].get(key) for r in rows]
                ax.fill_between(x,[v[0] if v else np.nan for v in ci],[v[1] if v else np.nan for v in ci],alpha=.18,label='group bootstrap95% CI')
                if dataset=='bedlam':
                    ax.plot(x,[r['metrics'].get('PVE_Clear_Full_mm',np.nan) for r in rows],'s--',label='PVE_Clear_Full_mm',markersize=3)
                ta.plot(x,[r['severe_degradation_rate'] for r in rows],'o-',label='>5mm case degradation, group weighted',markersize=3)
                ta.axhline(.05,color='red',linestyle='--',linewidth=1,label='predeclared5% trigger')
            ax.set(title=f'{backbone.upper()} / {dataset.upper()}',xlabel='Online updates K',ylabel='Error (mm)');ax.grid(alpha=.2);ax.legend(fontsize=7)
            ta.set(title=f'{backbone.upper()} / {dataset.upper()}',xlabel='Online updates K',ylabel='Weighted fraction',ylim=(-.02,1.02));ta.grid(alpha=.2);ta.legend(fontsize=7)
    primary=folder/'horizon_primary.png';tails=folder/'horizon_degradation_tail.png';fig.savefig(primary,dpi=170);tail.savefig(tails,dpi=170);plt.close(fig);plt.close(tail)
    return [primary,tails]


def fmt(value, percent=False):
    if not finite(value):return 'NA'
    return f'{value*100:.1f}%' if percent else f'{value:.3f}'


def report(run, result):
    run=Path(run); media=plots(run,result)
    text=['# TTT online update horizon diagnosis', '',
          '## 1. Protocol and evidence', '',
          f'Run: `{run}`. Status: **{"complete" if result["complete"] else "running / incomplete"}**.', '',
          'Same seed11 final Meta basis; per-video W starts at zero and follows one continuous SGD trajectory with the same two support inputs. '
          'The backbone, root trajectory, native50-step diffusion sampling, losses and learning rates remain fixed. '
          'Meta training used3 inner updates per episode and1024 outer updates per seed. This experiment extends online updates; it does not retrain A.', '',
          'The panel contains16 BEDLAM conditions (8arm/8leg,15 associated sources; two retained demo clips share a source) '
          'and8 EMDB120-frame chunks (one per subject). BEDLAM results are source equally weighted; EMDB results are subject equally weighted. '
          'All24 cases remain in the denominator. These are observed diagnostic datasets, not a fresh benchmark.', '',
          'K=0,10,...,100 is mandatory. If no stop condition is confirmed, continue in10-step increments up to1000. '
          'Within one domain, a rule must hold at two adjacent checkpoints: main error≥previous minimum+1mm; '
          'BEDLAM Clear PVE≥K0+1mm; or the group-weighted rate of case main-error degradation>5mm is≥5%. '
          'A numerical/input failure stops extension and is recorded as failure/fallback. All cases still complete the initial100-step diagnostic schedule.', '',
          '**GT is used only by a separate evaluator and by this diagnostic stopping rule. This is not a deployable GT-free stopping policy. '
          'The best observed K is descriptive and must not be reported as an independently selected deployment configuration.**', '',
          'The historical native BEDLAM region masks and root readouts differ slightly between DuoMo and GENMO; each uses its existing demo definition. '
          'Compare K within a backbone; do not interpret cross-backbone differences as a controlled method ranking. '
          'EMDB has no natural-occlusion visibility GT, so its main metric is whole-body MVE.', '',
          f'Panel SHA256: `{result["panel_sha256"]}`. Bootstrap:10,000 group draws, seed20261027, percentile95% interval.', '']
    for backbone,model in result['models'].items():
        text += [f'## {2 if backbone=="duomo" else 3}. {backbone.upper()}', '',
                 f'Last common K: **{model["last_common_k"]}**; stop extension: **{model["stop_extension"]}**; '
                 f'complete: **{model["complete"]}**; reason: `{model["termination_reason"]}`.', '']
        if model['triggers']:
            text += ['Confirmed rules: '+ '; '.join(f'{t["domain"]}/{t["rule"]}: K{t["first_flag_k"]}→K{t["confirmed_k"]}' for t in model['triggers'])+'.','']
        if model['failure_cases']:
            text += ['Failures:','']+[f'- `{x["case"]}`: {x["reason"]}' for x in model['failure_cases']]+['']
        for dataset,domain in model['domains'].items():
            rows=domain['rows']; main=domain['main_metric']
            text += [f'### {dataset.upper()} — {domain["group_count"]} groups / {domain["case_count"]} cases', '']
            if not rows:
                text += ['NA: no K has sealed evaluation results for all24 panel cases.',''];continue
            metric_names=(["PVE_H_Full_mm","PVE_Clear_Full_mm","PVE_All_Full_mm","PVE_H_595_mm","PVE_Clear_595_mm","PVE_All_595_mm"] if dataset=='bedlam'
                          else ["MVE_mm","MPJPE_mm","PA_MVE_mm","PA_MPJPE_mm"])+["VelocityError_mm_s","AccelError_mm_s2","Jerk_m_s3"]
            text += ['| K | '+' | '.join(metric_names)+' |', '|---|'+'---:|'*len(metric_names)]
            best={key:min((r['metrics'][key] for r in rows if finite(r['metrics'].get(key))),default=None) for key in metric_names}
            for r in rows:
                values=[]
                for key in metric_names:
                    v=r['metrics'].get(key);s=fmt(v)
                    if finite(v) and v==best[key]:s='**'+s+'**'
                    values.append(s)
                text.append('| '+str(r['K'])+' | '+' | '.join(values)+' |')
            text += ['', 'All error metrics↓. Units are encoded in the English metric names. Bold denotes the smallest value across the measured K values in this table.', '',
                     '| K | Gain vs K0 (mm)↑ | Delta vs previous (mm)↓ | Gain95% CI (mm) | Group Win Rate↑ | Severe Degradation Rate↓ | Fallback Cases | Support Loss | Adaptation Time (s/case) |',
                     '|---|---:|---:|---|---:|---:|---:|---:|---:|']
            gain_best=max((r['gain_vs_k0'][main] for r in rows if finite(r['gain_vs_k0'].get(main))),default=None)
            for r in rows:
                g=r['gain_vs_k0'][main];gs=fmt(g)
                if finite(g) and g==gain_best:gs='**'+gs+'**'
                ci=r['gain_ci95'].get(main);cis='['+', '.join(fmt(v) for v in ci)+']' if ci else 'NA'
                text.append('| '+' | '.join([str(r['K']),gs,fmt(r['delta_vs_previous'][main]),cis,fmt(r['win_rate'],True),
                    fmt(r['severe_degradation_rate'],True),str(r['fallback_count']),fmt(r['trace']['mean_support_loss']),fmt(r['trace']['mean_adaptation_seconds'])])+' |')
            text += ['', 'Gain=K0 error−current error. Delta=current error−previous checkpoint error. Group Win Rate counts groups whose mean main metric improves; '
                     'Severe Degradation Rate is the source/subject equally weighted fraction of cases whose main error increases by>5mm. '
                     'Fallback scores remain visible and are flagged; failure is not evidence of stability. Support loss and time are case means; time is measured compute time, not total queue wall time.', '']
            baseline=rows[0]['metrics'].get(main);last=rows[-1];valid=[r for r in rows if finite(r['metrics'].get(main))]
            if valid:
                best_row=min(valid,key=lambda r:r['metrics'][main]);ci=last['gain_ci95'].get(main)
                text += [f'Descriptive result: K0={fmt(baseline)}mm; final measured K{last["K"]}={fmt(last["metrics"].get(main))}mm; '
                         f'gain={fmt(last["gain_vs_k0"].get(main))}mm; best observed K={best_row["K"]}. '
                         f'Final group win rate={fmt(last["win_rate"],True)}. The best K uses the diagnostic data and is not a test-selected performance claim.', '']
    text += ['## 4. Curves, visual review and limitations', '']
    for p in media:text += [f'![{p.stem}](../assets/runs/{run.name}/plots/{p.name})','']
    visual=result['visual_review']; approved=bool(visual.get('approved') and visual.get('actual_image_inspection'))
    text += [f'Visual review: **{"approved according to the bound review" if approved else "pending / not approved"}**. '
             '`visual_review_final.json` is the source of truth; absent evidence is not approval.', '',
             'The experiment tests update-length behavior at one Meta seed and the current learning rates. '
             'More updates reuse the same support evidence. Lower2D support error need not imply better hidden3D pose. '
             'Root translation remains frozen; whole-body positional improvements do not establish trajectory, contact or temporal-quality gains. '
             'A plateau through1000 means no predeclared failure/degradation rule was confirmed within the measured range, not unlimited convergence.', '',
             'Machine-readable evidence: `summary.json`, `summary.csv`, `case_metrics.csv`, per-case evaluation/framewise JSON, '
             'online trace/receipts and the sealed panel/protocol. Natural-occlusion Hidden/Clear metrics are NA because visibility GT is unavailable; '
             'undefined fixed-panel metrics are kept NA and the denominator is not reduced.', '']
    path=ROOT/'skills'/REPORT_NAME;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('\n'.join(text));return path


def self_test(run):
    def row(k,main,clear=0,tail=0):
        return dict(K=k,metrics={'PVE_H_Full_mm':main,'MVE_mm':main,'PVE_Clear_Full_mm':clear},severe_degradation_rate=tail)
    tests=[]
    flags,tr=stop_rules([row(0,10),row(10,11.1),row(20,11.2)],'bedlam')
    assert any(t['rule']=='mean_regression' and t['confirmed_k']==20 for t in tr);tests.append('same_rule_adjacent_confirmed')
    _,tr=stop_rules([row(0,10),row(10,11.1),row(20,10,clear=1.1)],'bedlam')
    assert not tr;tests.append('different_rules_not_combined')
    _,tr=stop_rules([row(0,10),row(10,11.1),row(30,11.2)],'bedlam')
    assert not tr;tests.append('nonadjacent_points_not_combined')
    _,tr=stop_rules([row(k,10) for k in range(0,1001,10)],'emdb')
    assert not tr and final_state(1000,tr,[])['complete'];tests.append('plateau_reaches1000_without_false_degradation')
    state=final_state(90,[dict(confirmed_k=20)],[dict(case='x',reason='nonfinite')])
    assert state['stop_extension'] and not state['complete'];assert final_state(100,[],[dict(case='x')])['complete'];tests.append('failure_stops_extension_but_waits_for100')
    cases=[dict(name='a',source_group='S1',dataset='bedlam'),dict(name='b',source_group='S1',dataset='bedlam'),dict(name='c',source_group='S2',dataset='bedlam')]
    records={n:dict(metrics={'m':v}) for n,v in [('a',0),('b',2),('c',9)]}
    assert fixed_mean(list(group_values(cases,records,'m').values()))==5;tests.append('source_equal_not_case_equal')
    records['b']['metrics']['m']=None
    assert fixed_mean(list(group_values(cases,records,'m').values())) is None;tests.append('NA_keeps_fixed_denominator')
    assert bootstrap_ci([1,1,1])==[1,1];tests.append('deterministic_constant_bootstrap')
    receipt=dict(passed=True,tests=tests,source_sha256=sha(__file__),device='CPU only')
    write(Path(run)/'preflight/summary_tests.json',receipt);return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=DEFAULT_RUN)
    parser.add_argument('--report',action='store_true')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:print(json.dumps(self_test(args.run)));return
    result=summarize(args.run)
    if args.report:print('REPORT',report(args.run,result))
    print(json.dumps({b:{k:v for k,v in m.items() if k in ['last_common_k','stop_extension','complete','termination_reason']} for b,m in result['models'].items()}))


if __name__=='__main__':main()
