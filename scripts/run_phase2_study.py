"""Serial, resumable and bounded controlled validation study on a single GPU."""
import argparse
import fcntl
import os
from pathlib import Path
from drive_gaussian_world.common import read_json,write_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',default='data/processed/kitti_driving_dggt_quality_v1')
    parser.add_argument('--output',default='runs/phase2_sharp_study_20261202')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--projection-samples',type=int,choices=[1,2,3,4],default=1)
    parser.add_argument('--normalize-visibility',action='store_true')
    parser.add_argument('--stages',nargs='+',default=['multiscale','no_geometry','no_future_motion'])
    args=parser.parse_args()
    if not os.environ.get('CUDA_VISIBLE_DEVICES') or ',' in os.environ['CUDA_VISIBLE_DEVICES']:raise ValueError('exactly one physical GPU required')
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    lock=(root/'study.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from drive_gaussian_world.train import train
    from drive_gaussian_world.evaluate import evaluate
    from scripts.diagnose_phase2 import diagnose
    from scripts.diagnose_prediction import diagnose as diagnose_prediction
    from scripts.visualize_predictions import visualize
    import torch
    known={'projective':(False,False),'projective_no_geometry':(True,False),'projective_no_future_motion':(False,True),'v2':(False,False),'multiscale':(False,False),'no_geometry':(True,False),'no_future_motion':(False,True)}
    write_json(root/'protocol.json',dict(dataset=args.dataset,stages=args.stages,selection='validation only',seed=args.seed,
        physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],projection_samples=args.projection_samples,normalize_visibility=args.normalize_visibility,comparison='Same decoder capacity, optimizer, budgets and dataset.',
        future_motion_ablation='Only future actions zeroed; historical motion and speed remain observed.'))
    for name in args.stages:
        if name not in known:raise ValueError('unknown stage '+name)
        if (root/'STOP').exists():return
        ng,na=known[name];out=root/name
        write_json(root/'status.json',dict(status='RUNNING',stage=name,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES']))
        complete=(out/'training_summary.json').exists() and read_json(out/'training_summary.json')['status']=='COMPLETED'
        if not complete:
            train(args.dataset,out,steps=6000,batch_size=16,history=4,horizon=8,hidden=256,seed=args.seed,
                  threads=2,no_geometry=ng,no_actions=na,device='cuda:0',precision='fp32',
                  model_options=(dict(stochastic=64,decoder='projective',**({'projection_samples':args.projection_samples} if args.projection_samples!=1 else {}),**({'normalize_visibility':True} if args.normalize_visibility else {}),gradient_weight=.5,open_loop_weight=1.,rgb_weight=2.,kl_weight=.01,flow_weight=.05) if name.startswith('projective') else (dict(stochastic=64,decoder='spatial',open_loop_weight=1.,rgb_weight=2.,kl_weight=.01,flow_weight=.05) if name=='v2' else dict(stochastic=64,decoder='multiscale',appearance_scale=.15,gradient_weight=.5,open_loop_weight=1.,rgb_weight=2.,kl_weight=.01,flow_weight=.05))),
                  resume=(out/'last.pt').exists(),val_every=200,patience=8,min_delta=.0005,max_seconds=1800,memory_fraction=.15)
        if read_json(out/'training_summary.json')['status']!='COMPLETED':
            write_json(root/'status.json',dict(status='PAUSED',stage=name));return
        if not (out/'validation_metrics.json').exists():evaluate(args.dataset,out/'best.pt',out/'validation_metrics.json',split='val',batch_size=16,device='cuda:0',samples=5)
        if not (out/'phase2_diagnosis.json').exists():diagnose(out/'best.pt',out/'phase2_diagnosis.json')
        if not (out/'validation_diagnosis.json').exists():diagnose_prediction(args.dataset,out/'best.pt',out/'validation_diagnosis.json')
        if not (out/'visualizations/val_1.gif').exists():visualize(out/'best.pt',out/'visualizations')
        torch.cuda.empty_cache()
    write_json(root/'status.json',dict(status='COMPLETED',stages=args.stages,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES']))


if __name__=='__main__':main()
