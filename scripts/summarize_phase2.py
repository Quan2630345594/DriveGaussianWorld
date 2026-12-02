"""Summarize controlled validation records without consulting independent test results."""
import argparse
from pathlib import Path
import numpy as np
from drive_gaussian_world.common import read_json,write_json,sha256


def summarize(baseline,study,output,visual_reviewed=False,candidate="multiscale"):
    base=Path(baseline);root=Path(study)
    names=([candidate,'projective_no_geometry','projective_no_future_motion'] if candidate=='projective' else ['multiscale','no_geometry','no_future_motion'])
    sources={'clean_v2':base,**{name:root/name for name in names}}
    summary={};rows={}
    for name,directory in sources.items():
        if not (directory/'phase2_diagnosis.json').exists():continue
        d=read_json(directory/'phase2_diagnosis.json');v=read_json(directory/'validation_diagnosis.json')
        e=read_json(directory/'validation_metrics.json');t=read_json(directory/'training_summary.json')
        rows[name]=d['windows']
        summary[name]={'checkpoint_sha256':v['checkpoint_sha256'],'prior_mean':v['metrics'],
            'scenes':v['scenes'],'standard_validation':e['metrics'],'training':t,
            'dependency_diagnostics':d['strata']['all'],
            'artifact_hashes':{p:sha256(directory/p) for p in ['phase2_diagnosis.json','validation_diagnosis.json','validation_metrics.json','training_summary.json']}}
    checks={};selected='clean_v2'
    if 'clean_v2' in summary and candidate in summary:
        b=summary['clean_v2'];m=summary[candidate]
        checks={'psnr_gain':m['prior_mean']['prior_psnr']-b['prior_mean']['prior_psnr'],
            'both_logs_lower_l1':all(m['scenes'][k]['prior_l1']<b['scenes'][k]['prior_l1'] for k in b['scenes']),
            'lower_gradient_error':m['prior_mean']['prior_gradient_l1']<b['prior_mean']['prior_gradient_l1'],
            'fold_fraction':max(m['prior_mean']['flow_fold_fraction'],m['prior_mean'].get('fallback_flow_fold_fraction',0.)),'visual_reviewed':visual_reviewed}
        checks['numeric_pass']=checks['psnr_gain']>=.3 and checks['both_logs_lower_l1'] and checks['lower_gradient_error'] and checks['fold_fraction']<=.002
        if checks['numeric_pass'] and visual_reviewed:selected=candidate
    ego='analytic'
    # A tiny single-seed gain cannot establish a reliable residual improvement.
    # Keep the predeclared analytic fallback; any change requires explicit freeze evidence.
    report={'runs':summary,'selection_checks':checks,'selected':selected,'ego_policy':ego,
        'selection_scope':'Known validation only. No independent/known-test file is opened by this script.',
        'limits':['Architecture comparison changes several decoder components together.',
            'Single-seed retrained ablations need seed replication before claiming stable contribution.',
            'Input intervention results are dependency checks, not retrained ablations.']}
    write_json(output,report)
    print({'selected':selected,'ego_policy':ego,'checks':checks},flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--baseline',required=True);p.add_argument('--study',required=True);p.add_argument('--output',required=True)
    p.add_argument('--candidate',choices=['multiscale','projective'],default='multiscale')
    p.add_argument('--visual-reviewed',action='store_true',help='Fixed-window visual review PASSED, not merely performed');summarize(**vars(p.parse_args()))
