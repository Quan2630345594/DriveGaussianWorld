"""Validation-only error strata, input interventions and analytic ego diagnostics."""
import argparse
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import default_collate
from drive_gaussian_world.common import configure_runtime,move_to,write_json,sha256
from drive_gaussian_world.data.windows import DrivingWindows
from drive_gaussian_world.train import load_model
from drive_gaussian_world.evaluate import scores,baseline,trajectory


def diagnose(checkpoint,output,device='cuda:0'):
    selected=configure_runtime(42,2,device)
    if selected.type=='cuda':
        if not os.environ.get('CUDA_VISIBLE_DEVICES') or ',' in os.environ['CUDA_VISIBLE_DEVICES']:raise ValueError('exactly one GPU required')
        torch.cuda.set_per_process_memory_fraction(.15,selected)
    model,saved=load_model(checkpoint,selected);cfg=saved['config']
    ds=DrivingWindows(cfg['dataset'],'val',cfg['history'],cfg['horizon'])
    assert sha256(Path(cfg['dataset'])/'dataset.json')==saved['dataset_sha256']
    donors=np.random.default_rng(42).permutation(len(ds));rows=[]
    def infer(o,a,dt):return model(o,a,dt,sample=False)
    with torch.inference_mode():
        for start in range(0,len(ds),16):
            indices=list(range(start,min(start+16,len(ds))))
            batch=move_to(default_collate([ds[i] for i in indices]),selected)
            donor=move_to(default_collate([ds[int(donors[i])] for i in indices]),selected)
            o=batch['observation'];a=batch['condition']['actions'];dt=batch['condition']['dt'];gt=batch['target']['rgb']
            used=torch.zeros_like(a) if cfg['no_actions'] else a
            gate_rows=[];handle=None
            if model.decoder_kind=='multiscale':
                handle=model.spatial_decoder.up_full.register_forward_hook(lambda module,inputs,output:gate_rows.append(output[:,5:6].sigmoid().mean((1,2,3))))
            try:prediction=infer(o,used,dt)
            finally:
                if handle is not None:handle.remove()
            gate_mean=torch.stack(gate_rows,1).mean(1) if gate_rows else torch.zeros(len(indices),device=selected)
            zero_geom=dict(o);zero_geom['tokens']=torch.zeros_like(o['tokens']);zero_geom['mask']=torch.zeros_like(o['mask'])
            shuffled=dict(o);shuffled['tokens']=donor['observation']['tokens'];shuffled['mask']=donor['observation']['mask']
            interventions={'full':prediction,'geometry_zero':infer(zero_geom,used,dt),
                'geometry_shuffled':infer(shuffled,used,dt),'future_motion_zero':infer(o,torch.zeros_like(a),dt),
                'future_motion_shuffled':infer(o,donor['condition']['actions'],dt),'persistence':baseline(batch)}
            if 'projective_prior_rgb' in prediction:
                interventions['projective_prior']={**baseline(batch,'action_warp'),'rgb':prediction['projective_prior_rgb']}
            if 'warp_rgb' in prediction:
                interventions['warp_only']={**prediction,'rgb':prediction['warp_rgb']}
            elif 'flow' in prediction:
                flow=prediction['flow'];b,t,_,h,w=flow.shape
                yy,xx=torch.meshgrid(torch.arange(h,device=selected),torch.arange(w,device=selected),indexing='ij')
                grid=torch.stack([2*(xx+flow[:,:,0])/(w-1)-1,2*(yy+flow[:,:,1])/(h-1)-1],-1).reshape(b*t,h,w,2)
                anchor=o['rgb'][:,-1,None].expand(-1,t,-1,-1,-1).reshape(b*t,3,h,w)
                warped=F.grid_sample(anchor,grid,padding_mode='border',align_corners=True).reshape(b,t,3,h,w)
                interventions['warp_only']={**prediction,'rgb':warped}
            metric_rows={name:scores(pred,batch['target']) for name,pred in interventions.items()}
            sampled=model.sample_predictions(o,used,dt,count=5,seed=42)
            sample_rgb=sampled['rgb'];sample_mse=(sample_rgb-gt[None]).square().mean((3,4,5))
            temporal_gt=gt-o['rgb'][:,-1,None]
            for i,index in enumerate(indices):
                row={'window':index,'scene':batch['scene_id'][i],'anchor':int(batch['anchor'][i]),
                     'speed':float(o['speed'][i,-1]),'mean_abs_yaw_rate':float(a[i,:,1].abs().mean()),
                     'target_gradient_energy':float(((gt[i][..., :,1:]-gt[i][..., :,:-1]).abs().mean()+(gt[i][...,1:,:]-gt[i][...,:-1,:]).abs().mean())*.5),
                     'gt_change':float(temporal_gt[i].abs().mean()),'appearance_gate_mean':float(gate_mean[i]),
                     'sample_rgb_std':float(sample_rgb[:,i].std(0,unbiased=False).mean()),
                     'best_of_5_rgb_psnr':float((-10*sample_mse[:,i].mean(1).min().clamp_min(1e-10).log10())),
                     'full_mean_ego_bias':(prediction['ego'][i]-batch['target']['ego'][i]).mean(0).tolist()}
                # Region errors are fixed pixel regions, NOT object/dynamic labels.
                for name,pred in interventions.items():
                    row[name]={k:v[i] for k,v in metric_rows[name].items()}
                    error=(pred['rgb'][i]-gt[i]).abs()
                    image=pred['rgb'][i]
                    row[name]['gradient_energy']=float(((image[..., :,1:]-image[..., :,:-1]).abs().mean()+(image[...,1:,:]-image[...,:-1,:]).abs().mean())*.5)
                    row[name]['central_l1']=float(error[...,8:28,24:72].mean())
                    row[name]['rgb_change_from_full']=float((pred['rgb'][i]-prediction['rgb'][i]).abs().mean())
                rows.append(row)
    def aggregate(items):
        if not items:return {'windows':0}
        names=list(rows[0]['full']);methods=list(interventions)
        result={'windows':len(items),'metrics':{method:{key:float(np.mean([r[method][key] for r in items])) for key in names} for method in methods}}
        result['target_gradient_energy']=float(np.mean([r['target_gradient_energy'] for r in items]))
        result['appearance_gate_mean']=float(np.mean([r['appearance_gate_mean'] for r in items]))
        result['sample_rgb_std']=float(np.mean([r['sample_rgb_std'] for r in items]))
        result['ego_bias']=np.mean([r['full_mean_ego_bias'] for r in items],axis=0).tolist()
        return result
    strata={'all':aggregate(rows)}
    for scene in sorted({r['scene'] for r in rows}):strata[scene]=aggregate([r for r in rows if r['scene']==scene])
    for name,low,high in [('speed_0_5',0,5),('speed_5_10',5,10),('speed_10_plus',10,float('inf'))]:
        strata[name]=aggregate([r for r in rows if low<=r['speed']<high])
    for name,low,high in [('yaw_0_002',0,.02),('yaw_002_01',.02,.1),('yaw_01_plus',.1,float('inf'))]:
        strata[name]=aggregate([r for r in rows if low<=r['mean_abs_yaw_rate']<high])
    report={'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),'training_dataset_sha256':saved['dataset_sha256'],
        'split':'val','decoder':model.decoder_kind,'flow_interpretation':'residual on projective render' if model.decoder_kind=='projective' else 'inverse anchor sampling','strata':strata,'windows':rows,
        'caveats':['Input interventions and removing appearance at inference are dependency diagnostics, not retrained ablations.',
        'Central region is not an object mask. Motion labels are future scenario conditions, not issued controls.',
        'Five-sample variation is not evidence of calibrated multimodal futures.',
        'Validation windows overlap; observations are correlated.']}
    write_json(output,report);print({k:{'windows':v['windows'],'psnr':v.get('metrics',{}).get('full',{}).get('psnr_db')} for k,v in strata.items()},flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cuda:0')
    diagnose(**vars(p.parse_args()))
