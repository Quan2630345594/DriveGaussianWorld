"""Validation-only diagnosis; posterior uses future observations solely as an oracle diagnostic."""
import argparse
import os
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from drive_gaussian_world.train import load_model
from drive_gaussian_world.common import configure_runtime,move_to,write_json,sha256
from drive_gaussian_world.data.windows import DrivingWindows


def diagnose(dataset,checkpoint,output,device='cuda:0'):
    selected=configure_runtime(42,2,device)
    if selected.type=='cuda':
        if not os.environ.get('CUDA_VISIBLE_DEVICES') or len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))!=1:raise ValueError('Set CUDA_VISIBLE_DEVICES to exactly one GPU')
        torch.cuda.set_per_process_memory_fraction(.15,selected)
    model,ckpt=load_model(checkpoint,selected);cfg=ckpt['config']
    if sha256(Path(dataset)/'dataset.json')!=ckpt['dataset_sha256']:raise ValueError('checkpoint dataset provenance mismatch')
    ds=DrivingWindows(dataset,'val',cfg['history'],cfg['horizon'])
    rows=[]
    with torch.inference_mode():
        for batch in DataLoader(ds,batch_size=16):
            batch=move_to(batch,selected);o=batch['observation'];a=batch['condition']['actions'];dt=batch['condition']['dt'];gt=batch['target']['rgb']
            if cfg.get('no_actions'):a=torch.zeros_like(a)
            state=model.observe(o,sample=False)
            prior=model.rollout(state,a,dt,sample=False)
            posterior,_=model._roll(state,a,dt,sample=False,target=batch['target'])
            hook=model.feature.register_forward_hook(lambda module,inputs,output:torch.zeros_like(output))
            try:latent_zero=model.rollout(state,a,dt,sample=False)
            finally:hook.remove()
            changed=a.clone();changed[:,:,1]+=0.3
            altered=model.rollout(state,changed,dt,sample=False)
            persistence=o['rgb'][:,-1,None].expand_as(gt)
            for i,scene in enumerate(batch['scene_id']):
                row=dict(scene_id=scene)
                for label,pred in [('prior',prior['rgb']),('posterior_oracle',posterior['rgb']),('persistence',persistence),('latent_zero',latent_zero['rgb'])]:
                    mse=(pred[i]-gt[i]).square().mean((1,2,3))
                    row[label+'_psnr']=float((-10*torch.log10(mse.clamp_min(1e-10))).mean())
                    row[label+'_l1']=float((pred[i]-gt[i]).abs().mean())
                    dx=(pred[i][...,:,1:]-pred[i][...,:,:-1])-(gt[i][...,:,1:]-gt[i][...,:,:-1])
                    dy=(pred[i][...,1:,:]-pred[i][...,:-1,:])-(gt[i][...,1:,:]-gt[i][...,:-1,:])
                    row[label+'_gradient_l1']=float((dx.abs().mean()+dy.abs().mean())/2)
                for flow_name in ['flow','fallback_flow']:
                    if flow_name not in prior:continue
                    flow=prior[flow_name][i]
                    dx=flow[..., :,1:]-flow[..., :,:-1];dy=flow[...,1:,:]-flow[...,:-1,:]
                    ux,vx=dx[:,0,:-1,:],dx[:,1,:-1,:]
                    uy,vy=dy[:,0,:,:-1],dy[:,1,:,:-1]
                    det=(1+ux)*(1+vy)-vx*uy
                    row[flow_name+'_fold_fraction']=float((det<=0).float().mean())
                    row[flow_name+'_tv']=float(dx.abs().mean()+dy.abs().mean())
                if 'geometry_trust' in prior:
                    row['geometry_trust_mean']=float(prior['geometry_trust'][i].mean())
                    row['projection_support_mean']=float(prior['render_support'][i].mean())
                row['latent_ablation_rgb_change']=float((prior['rgb'][i]-latent_zero['rgb'][i]).abs().mean())
                row['rgb_change_from_persistence']=float((prior['rgb'][i]-persistence[i]).abs().mean())
                row['rgb_action_response']=float((prior['rgb'][i]-altered['rgb'][i]).abs().mean())
                row['ego_action_response']=float((prior['ego'][i]-altered['ego'][i]).abs().mean())
                rows.append(row)
    keys=[key for key in rows[0] if key!='scene_id']
    def aggregate(items):return {key:sum(row[key] for row in items)/len(items) for key in keys}
    report=dict(decoder=model.decoder_kind,flow_interpretation='residual on projective render' if model.decoder_kind=='projective' else 'inverse anchor sampling',split='val',windows=len(rows),checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),dataset_sha256=ckpt['dataset_sha256'],metrics=aggregate(rows),
        scenes={scene:aggregate([r for r in rows if r['scene_id']==scene]) for scene in sorted({r['scene_id'] for r in rows})},
        caveats=['Posterior reads future targets: diagnosis only, not deployable prediction.',
                 'Yaw perturbation tests sensitivity, not counterfactual accuracy.',
                 'Zeroing the decoder latent feature is an out-of-distribution dependency diagnostic, not a retrained architecture ablation.'])
    write_json(output,report);print(report,flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--output',required=True);p.add_argument('--device',default='cuda:0');diagnose(**vars(p.parse_args()))
