"""Bounded spatial-RSSM experiment; validation diagnostics, no automatic test tuning."""
import argparse
import fcntl
import os
from pathlib import Path
from drive_gaussian_world.common import read_json, write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',default='data/processed/kitti_driving_dggt_full')
    p.add_argument('--output',default='runs/rssm_spatial_v2_20261201')
    p.add_argument('--config',default='configs/rssm_spatial_v2.json')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if not os.environ.get('CUDA_VISIBLE_DEVICES') or ',' in os.environ['CUDA_VISIBLE_DEVICES']:
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES to exactly one physical GPU')
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    lock=out.with_suffix('.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=read_json(args.config)
    from drive_gaussian_world.train import train
    from drive_gaussian_world.evaluate import evaluate
    from scripts.diagnose_prediction import diagnose
    done=(out/'training_summary.json').exists() and read_json(out/'training_summary.json')['status']=='COMPLETED'
    if not done:
        train(args.dataset,out,**cfg['model'],**cfg['training'],device='cuda:0',
              precision=cfg['precision'],threads=cfg['threads'],seed=cfg['seed'],resume=args.resume)
    summary=read_json(out/'training_summary.json')
    if summary['status']!='COMPLETED':
        print(f"Paused: {summary['stop_reason']}. Checkpoint retained.",flush=True)
        return
    report=diagnose(args.dataset,out/'best.pt',out/'validation_diagnosis.json')
    metrics=report['metrics']
    checks=dict(psnr_gain_db=metrics['prior_psnr']-metrics['persistence_psnr'],
        lower_l1=metrics['prior_l1']<metrics['persistence_l1'],
        action_sensitive=metrics['rgb_action_response']>1e-4,
        each_log_improves=all(r['prior_psnr']>r['persistence_psnr'] and r['prior_l1']<r['persistence_l1'] for r in report['scenes'].values()))
    checks['numeric_checks_passed']=checks['psnr_gain_db']>=.5 and all(checks[k] for k in ('lower_l1','action_sensitive','each_log_improves'))
    checks['visual_review_required']=True
    checks['scope']='Engineering validation; not blind test or counterfactual accuracy.'
    write_json(out/'quality_checks.json',checks)
    evaluate(args.dataset,out/'best.pt',out/'validation_metrics.json',split='val',batch_size=16,device='cuda:0',samples=5)
    from scripts.visualize_predictions import visualize
    visualize(out/'best.pt',out/'visualizations')
    print('Validation artifacts ready. Inspect fixed-window GIFs before accepting.',flush=True)


if __name__=='__main__':main()
