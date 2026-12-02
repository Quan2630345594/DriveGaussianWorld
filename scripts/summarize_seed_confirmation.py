"""Validate paired old-validation evidence; never open independent/test results."""
import argparse
import statistics
import math
from pathlib import Path
from drive_gaussian_world.common import read_json,write_json,sha256


def pair_record(seed,hybrid,baseline,review):
    paths=[Path(hybrid),Path(baseline)];records=[]
    for directory in paths:
        required=['config.json','training_summary.json','validation_diagnosis.json','best.pt']
        if any(not (directory/name).exists() for name in required):return None
        cfg=read_json(directory/'config.json');train=read_json(directory/'training_summary.json')
        if train['status']!='COMPLETED':return None
        if cfg['seed']!=seed or train['seed']!=seed:raise ValueError('mislabeled training seed')
        diagnosis=read_json(directory/'validation_diagnosis.json')
        if diagnosis['split']!='val':raise ValueError('confirmation must use validation only')
        digest=sha256(directory/'best.pt')
        if diagnosis['checkpoint_sha256']!=digest or train['checkpoint_sha256']!=digest:
            raise ValueError('checkpoint/report hash mismatch')
        if cfg['no_geometry'] or cfg['no_actions']:raise ValueError('confirmation requires full models')
        records.append(dict(config=cfg,training=train,diagnosis=diagnosis,checkpoint_sha256=digest))
    full,base=records
    for key in ['dataset','seed','hidden','history','horizon','batch_size','steps','lr','precision','val_every','patience','min_delta','max_seconds']:
        if full['config'][key]!=base['config'][key]:raise ValueError('paired recipe mismatch: '+key)
    if full['config']['model_options'].get('decoder')!='projective' or not full['config']['model_options'].get('hybrid_fill'):
        raise ValueError('hybrid decoder required')
    if base['config']['model_options'].get('decoder')!='spatial':raise ValueError('V2 baseline required')
    for key,default in [('stochastic',32),('kl_weight',.1),('kl_balance',.8),('free_nats',1.),('open_loop_weight',0.),('rgb_weight',0.),('flow_weight',0.)]:
        if full['config']['model_options'].get(key,default)!=base['config']['model_options'].get(key,default):
            raise ValueError('shared RSSM options mismatch: '+key)
    a=full['diagnosis'];b=base['diagnosis']
    if a['dataset_sha256']!=b['dataset_sha256']:raise ValueError('paired dataset hash mismatch')
    if set(a['scenes'])!=set(b['scenes']) or a['windows']!=b['windows']:raise ValueError('paired validation support mismatch')
    r=read_json(review) if Path(review).exists() else {}
    visual=(r.get('relative_visual_pass') is True and r.get('all_future_steps') is True
            and set(r.get('reviewed_logs',[]))==set(a['scenes'])
            and r.get('checkpoint_sha256')==full['checkpoint_sha256']
            and r.get('matched_baseline_checkpoint_sha256')==base['checkpoint_sha256'])
    for diagnosis in [a,b]:
        values=list(diagnosis['metrics'].values())+[x['prior_l1'] for x in diagnosis['scenes'].values()]
        if not all(math.isfinite(v) for v in values):raise ValueError('non-finite confirmation metrics')
    m=a['metrics'];n=b['metrics'];gain=m['prior_psnr']-n['prior_psnr']
    checks=dict(psnr_gain_db=gain,both_logs_lower_l1=all(a['scenes'][k]['prior_l1']<b['scenes'][k]['prior_l1'] for k in b['scenes']),
        max_sampling_fold=max(m['flow_fold_fraction'],m.get('fallback_flow_fold_fraction',0.)),relative_visual_pass=visual)
    checks['numeric_pass']=(gain>=(.3 if seed==42 else 0.) and (seed==42 or gain>0.)
        and checks['both_logs_lower_l1'] and checks['max_sampling_fold']<=.002
        and (seed!=42 or m['prior_gradient_l1']<n['prior_gradient_l1']))
    checks['pass']=checks['numeric_pass'] and visual
    return dict(seed=seed,checks=checks,hybrid=full,baseline=base,review=r)


def summarize(seed42,baseline42,seed17,seed303,output):
    main=Path(seed42);roots={17:Path(seed17),303:Path(seed303)}
    pairs={42:pair_record(42,main/'projective',baseline42,main/'visual_review/decision.json')}
    for seed,root in roots.items():pairs[seed]=pair_record(seed,root/'projective',root/'v2',root/'visual_review/decision.json')
    available=[p for p in pairs.values() if p is not None]
    if len({p['hybrid']['diagnosis']['dataset_sha256'] for p in available})>1:raise ValueError('confirmation datasets differ across seeds')
    if available:
        reference=available[0]
        for pair in available[1:]:
            for name in ['hybrid','baseline']:
                x={k:v for k,v in reference[name]['config'].items() if k!='seed'}
                y={k:v for k,v in pair[name]['config'].items() if k!='seed'}
                if x!=y:raise ValueError('recipe differs across confirmation seeds')
    complete=len(available)==3;confirmed=complete and all(p['checks']['pass'] for p in available)
    def stats(values):return dict(mean=statistics.mean(values),sample_std=statistics.stdev(values) if len(values)>1 else None,n=len(values))
    aggregate={}
    if available:
        for name in ['hybrid','baseline']:
            aggregate[name]={metric:stats([p[name]['diagnosis']['metrics'][metric] for p in available]) for metric in ['prior_psnr','prior_l1','prior_gradient_l1']}
        aggregate['paired_psnr_gain_db']=stats([p['checks']['psnr_gain_db'] for p in available])
    report=dict(status='CONFIRMED_ON_KNOWN_VALIDATION' if confirmed else ('REJECTED' if complete else 'INCOMPLETE'),
        pairs={str(k):v for k,v in pairs.items()},aggregate=aggregate,missing_seeds=[k for k,v in pairs.items() if v is None],
        fixed_candidate_seed=42,ego_policy='analytic',candidate_checkpoint_sha256=pairs[42]['hybrid']['checkpoint_sha256'] if confirmed else None,
        scope='Old validation only; no independent dataset or result is opened. Architecture and supervision change together; report measured parameter counts.',
        limitations=['Seed42 was used for development/model selection; only17/303 are preregistered additional confirmations.','Descriptive variation across seeds, not significance or uncertainty calibration.','Validation windows overlap and have only two scene IDs.','Visual pass is relative to V2; foreground/disocclusion errors remain.','A confirmation is not an independent evaluation or full Dreamer RL result.'])
    write_json(output,report);print(dict(status=report['status'],missing_seeds=report['missing_seeds'],checks={k:v['checks'] for k,v in report['pairs'].items() if v}),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['seed42','baseline42','seed17','seed303','output']:p.add_argument('--'+key,required=True)
    summarize(**vars(p.parse_args()))
