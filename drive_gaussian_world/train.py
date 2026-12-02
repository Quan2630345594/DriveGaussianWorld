"""Action-conditioned world-model training with explicit device and precision control."""
from __future__ import annotations
import argparse
import json
import platform
import time
from pathlib import Path
from drive_gaussian_world.common import configure_runtime,resolve_device,move_to,precision_context,fresh_dir,read_json,write_json,sha256

def optimizer_update(model,optimizer,scaler):
    """Allow GradScaler to skip overflowing FP16 gradients before clipping."""
    import torch
    scaler.unscale_(optimizer)
    if scaler.is_enabled() and any(p.grad is not None and not torch.isfinite(p.grad).all()
                                  for p in model.parameters()):
        scaler.step(optimizer)  # unscale_ recorded the overflow; no weight update.
        scaler.update()
        return None,False
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    if not torch.isfinite(norm):raise RuntimeError('non-finite gradient norm')
    scaler.step(optimizer);scaler.update()
    return float(norm),True

def train(dataset,output,steps=200,batch_size=4,history=3,horizon=4,hidden=96,lr=0.0003,
          seed=42,threads=2,no_geometry=False,no_actions=False,device='cuda',precision='fp32',num_workers=0,backend='rssm',model_options=None,resume=False,val_every=200,patience=10,min_delta=0.0001,max_seconds=18000,memory_fraction=0.15):
    if min(steps,batch_size,history,horizon,hidden,threads)<=0 or num_workers<0 or lr<=0:
        raise ValueError('invalid training hyperparameters')
    if val_every<1 or patience<1 or max_seconds<=0 or not 0<memory_fraction<=1:raise ValueError('invalid runtime budget')
    if model_options is None:model_options={'stochastic':64,'decoder':'projective','open_loop_weight':1.0,'rgb_weight':2.0,'kl_weight':0.01,'flow_weight':0.05,'gradient_weight':0.5,'projection_samples':3,'normalize_visibility':True,'hybrid_fill':True}
    selected=configure_runtime(seed,threads,device)
    # Validate precision before creating artifacts or loading the data.
    precision_context(selected,precision)
    import torch
    if selected.type=='cuda':
        import os
        if len(os.environ.get('CUDA_VISIBLE_DEVICES','').split(','))!=1 or not os.environ.get('CUDA_VISIBLE_DEVICES'):
            raise ValueError('Set CUDA_VISIBLE_DEVICES to exactly one GPU')
        torch.cuda.set_per_process_memory_fraction(memory_fraction,selected)
        # Serial studies share a process; do not inherit the previous model's peak.
        torch.cuda.reset_peak_memory_stats(selected)
    from torch.utils.data import DataLoader
    from drive_gaussian_world.data.schema import validate_dataset
    from drive_gaussian_world.data.windows import DrivingWindows
    from drive_gaussian_world.models import build_world_model,world_loss
    dataset=Path(dataset)
    validate_dataset(dataset)
    if read_json(dataset/'dataset.json').get('evaluation_only'):raise ValueError('evaluation-only datasets cannot be used for training')
    output=Path(output) if resume else fresh_dir(output)
    dataset_hash=sha256(dataset/'dataset.json')
    configuration={'dataset':str(dataset),'steps':steps,'batch_size':batch_size,'history':history,
        'horizon':horizon,'hidden':hidden,'lr':lr,'seed':seed,'threads':threads,
        'no_geometry':no_geometry,'no_actions':no_actions,'device':str(selected),
        'precision':precision,'num_workers':num_workers,'backend':backend,'model_options':model_options or {},'val_every':val_every,'patience':patience,
        'min_delta':min_delta,'max_seconds':max_seconds,'memory_fraction':memory_fraction}
    if resume and read_json(output/'config.json')!=configuration:raise ValueError('resume config mismatch')
    write_json(output/'config.json',configuration)
    trainset=DrivingWindows(dataset,'train',history,horizon)
    valset=DrivingWindows(dataset,'val',history,horizon)
    generator=torch.Generator().manual_seed(seed)
    options={'batch_size':batch_size,'num_workers':num_workers,'pin_memory':selected.type=='cuda'}
    validation=DataLoader(valset,shuffle=False,**options)
    model=build_world_model(backend,hidden,not no_geometry,model_options).to(selected)
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr)
    scaler=torch.amp.GradScaler('cuda',enabled=selected.type=='cuda' and precision=='fp16')
    best=float('inf');reference=float('inf');stale=0;start_step=0;prior_elapsed=0.;stop_reason='max_steps'
    optimizer_updates=0;overflow_skips=0
    if resume:
        saved=torch.load(output/'last.pt',map_location='cpu',weights_only=True)
        if saved['dataset_sha256']!=dataset_hash:raise ValueError('resume dataset mismatch')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler'])
        best=saved['best'];reference=saved['reference'];stale=saved['stale'];start_step=saved['step'];prior_elapsed=saved['elapsed_s']
        optimizer_updates=saved.get('optimizer_updates',start_step);overflow_skips=saved.get('overflow_skips',0)
        torch.set_rng_state(saved['rng']);generator.set_state(saved['loader_rng'])
        if selected.type=='cuda':torch.cuda.set_rng_state(saved['cuda_rng'],selected)
    # Sampling with replacement makes the loader position independent of epoch boundaries.
    def batches():
        while True:
            ids=torch.randint(len(trainset),(batch_size,),generator=generator).tolist()
            yield torch.utils.data.default_collate([trainset[i] for i in ids])
    start=time.monotonic();iterator=batches();step=start_step
    def save_last():
        tmp=output/'last.tmp.pt'
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
            config=configuration,step=step,best=best,reference=reference,stale=stale,
            optimizer_updates=optimizer_updates,overflow_skips=overflow_skips,
            elapsed_s=prior_elapsed+time.monotonic()-start,dataset_sha256=dataset_hash,
            rng=torch.get_rng_state(),loader_rng=generator.get_state(),
            cuda_rng=torch.cuda.get_rng_state(selected) if selected.type=='cuda' else None),tmp)
        tmp.replace(output/'last.pt')
    for step in range(start_step+1,steps+1):
        batch=next(iterator)
        batch=move_to(batch,selected)
        model.train();optimizer.zero_grad(set_to_none=True)
        actions=batch['condition']['actions']
        if no_actions:actions=torch.zeros_like(actions)
        with precision_context(selected,precision):
            loss,losses=model.training_loss(batch['observation'],actions,batch['condition']['dt'],batch['target'])
        if not torch.isfinite(loss):raise RuntimeError('non-finite training loss')
        scaler.scale(loss).backward()
        norm,updated=optimizer_update(model,optimizer,scaler)
        optimizer_updates+=int(updated);overflow_skips+=int(not updated)
        if step==1 or step%val_every==0 or step==steps:
            model.eval();vtotal=0.;count=0
            # Fixed validation RNG gives each checkpoint the same stochastic draws.
            rng_devices=[selected.index if selected.index is not None else torch.cuda.current_device()] if selected.type=='cuda' else []
            with torch.random.fork_rng(devices=rng_devices),torch.inference_mode():
                torch.random.default_generator.manual_seed(seed)
                if selected.type=='cuda':
                    with torch.cuda.device(selected):torch.cuda.manual_seed(seed)
                for vb in validation:
                    vb=move_to(vb,selected);va=vb['condition']['actions']
                    if no_actions:va=torch.zeros_like(va)
                    with precision_context(selected,precision):
                        vp=model(vb['observation'],va,vb['condition']['dt'])
                        vl,_=world_loss(vp,vb['target'])
                    n=len(va);vtotal+=vl.item()*n;count+=n
            validation_loss=vtotal/count
            record={'step':step,'train':losses,'val_total':validation_loss,
                    'gradient_norm':norm,'optimizer_updates':optimizer_updates,'overflow_skips':overflow_skips,
                    'loss_scale':scaler.get_scale(),'elapsed_s':prior_elapsed+time.monotonic()-start,
                    'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(selected) if selected.type=='cuda' else None}
            with (output/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            if validation_loss<best:
                best=validation_loss
                torch.save({'model':model.state_dict(),'config':configuration,'step':step,
                    'dataset_sha256':sha256(dataset/'dataset.json'),'selection_split':'val'},output/'best.pt')
            if validation_loss<reference-min_delta:reference=validation_loss;stale=0
            else:stale+=1
            save_last()
            write_json(output/'status.json',dict(status='RUNNING',step=step,best_val_loss=best,stale=stale))
            print(f'step {step}/{steps} train={loss.item():.4f} val={validation_loss:.4f} device={selected}',flush=True)
            if stale>=patience:stop_reason='validation_plateau';break
        if (output/'STOP').exists():stop_reason='stop_requested';break
        if prior_elapsed+time.monotonic()-start>=max_seconds:stop_reason='time_budget';break
    save_last()
    if selected.type=='cuda':torch.cuda.synchronize(selected)
    write_json(output/'training_summary.json',{'status':'COMPLETED' if stop_reason in ('max_steps','validation_plateau') else 'PAUSED','stop_reason':stop_reason,'device':str(selected),'seed':seed,
        'precision':precision,'backend':backend,'model_options':model_options or {},'steps':step,'train_windows':len(trainset),'val_windows':len(valset),
        'optimizer_updates':optimizer_updates,'overflow_skips':overflow_skips,'loss_scale':scaler.get_scale(),
        'parameters':sum(p.numel() for p in model.parameters()),'best_val_loss':best,
        'wall_seconds':prior_elapsed+time.monotonic()-start,
        'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(selected) if selected.type=='cuda' else None,
        'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(selected) if selected.type=='cuda' else None,'checkpoint_sha256':sha256(output/'best.pt'),
        'torch':str(torch.__version__),'python':platform.python_version(),
        'geometry_sources':sorted({e['geometry_source'] for e in read_json(dataset/'dataset.json')['episodes']})})
    write_json(output/'status.json',read_json(output/'training_summary.json'))
    return str(output/'best.pt')

def load_model(checkpoint,device='cuda'):
    import torch
    from drive_gaussian_world.models import build_world_model
    selected=resolve_device(device)
    ckpt=torch.load(checkpoint,map_location='cpu',weights_only=True)
    cfg=ckpt['config'];model=build_world_model(cfg.get('backend','rssm'),cfg['hidden'],not cfg['no_geometry'],cfg.get('model_options'))
    model.load_state_dict(ckpt['model'],strict=True);model.to(selected).eval()
    return model,ckpt

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--output',required=True)
    for name,default in [('steps',20000),('batch-size',32),('history',3),('horizon',4),('hidden',96),('seed',42),('threads',2),('num-workers',0)]:
        p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--lr',type=float,default=0.0003)
    p.add_argument('--backend',choices=['rssm'],default='rssm')
    p.add_argument('--model-options',type=json.loads,default=None,help='Backend options as a JSON object')
    p.add_argument('--device',default='cuda',help='cuda, cuda:N, cpu or auto')
    p.add_argument('--precision',choices=['fp32','fp16','bf16'],default='fp32')
    p.add_argument('--no-geometry',action='store_true');p.add_argument('--no-actions',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--val-every',type=int,default=200);p.add_argument('--patience',type=int,default=10)
    p.add_argument('--min-delta',type=float,default=0.0001);p.add_argument('--max-seconds',type=float,default=18000)
    p.add_argument('--memory-fraction',type=float,default=0.15)
    print(train(**vars(p.parse_args())))
if __name__=='__main__':main()
