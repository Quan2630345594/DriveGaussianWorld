"""Full-cache baseline, validation selection, and one final held-out evaluation."""
import argparse
import fcntl
import os
from pathlib import Path
import time

from drive_gaussian_world.common import read_json,write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');args=p.parse_args()
    if not os.environ.get('CUDA_VISIBLE_DEVICES') or ',' in os.environ['CUDA_VISIBLE_DEVICES']:
        raise RuntimeError('Exactly one physical GPU must be visible')
    out=Path('runs/rssm_phase1_20261201');out.parent.mkdir(exist_ok=True)
    lock=(out.parent/'rssm_phase1_20261201.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    dataset=Path('data/processed/kitti_driving_dggt_full')
    from drive_gaussian_world.train import train,load_model
    from drive_gaussian_world.data.windows import DrivingWindows
    from drive_gaussian_world.evaluate import evaluate
    import torch
    if args.resume and (out/'stage_status.json').exists() and read_json(out/'stage_status.json')['status']=='COMPLETED':
        print('Phase already completed; nothing to run',flush=True);return
    completed=(out/'training_summary.json').exists() and read_json(out/'training_summary.json')['status']=='COMPLETED'
    if not completed:
        train(dataset,out,steps=20000,batch_size=16,history=4,horizon=8,hidden=256,
            seed=42,threads=2,device='cuda:0',precision='fp32',model_options={'stochastic':64},
            resume=args.resume,val_every=200,patience=10,min_delta=0.0001,max_seconds=18000,memory_fraction=0.15)
    summary=read_json(out/'training_summary.json')
    if summary['status']!='COMPLETED' and summary['stop_reason']!='time_budget':
        write_json(out/'stage_status.json',dict(status='PAUSED',reason=summary['stop_reason']));return
    write_json(out/'stage_status.json',dict(status='EVALUATING',pid=os.getpid()))
    if not (out/'test.json').exists():
        evaluate(dataset,out/'best.pt',out/'test.json',batch_size=16,device='cuda:0',samples=5,seed=42)
    model,ckpt=load_model(out/'best.pt','cuda:0')
    from PIL import Image,ImageDraw
    import numpy as np
    from torch.utils.data import default_collate
    from drive_gaussian_world.common import move_to
    ds=DrivingWindows(dataset,'test',4,8)
    # Fixed first window per held-out log; no selection based on visual success.
    indices=[next(i for i,(ei,end) in enumerate(ds.windows) if ei==episode) for episode in range(len(ds.episodes))]
    for sample,index in enumerate(indices):
        torch.manual_seed(42)
        batch=move_to(default_collate([ds[index]]),'cuda:0')
        with torch.inference_mode():pred=model(batch['observation'],**batch['condition'])
        frames=[]
        for t in range(8):
            frame=Image.new('RGB',(1152,190),(15,23,38));draw=ImageDraw.Draw(frame)
            draw.text((8,5),f'{batch["scene_id"][0]} | future step {t+1} | logged-motion condition',fill='white')
            for j,(label,rgb) in enumerate([('Ground truth',batch['target']['rgb'][0,t]),('RSSM open-loop',pred['rgb'][0,t]),('Persistence',batch['observation']['rgb'][0,-1])]):
                draw.text((j*384+8,30),label,fill='white')
                im=Image.fromarray((rgb.cpu().numpy().transpose(1,2,0).clip(0,1)*255).astype(np.uint8))
                frame.paste(im.resize((384,128)),(384*j,55))
            frames.append(frame)
        frames[0].save(out/f'test_rollout_{sample}.gif',save_all=True,append_images=frames[1:],duration=300,loop=0)
    rows=[__import__('json').loads(line) for line in (out/'metrics.jsonl').read_text().splitlines()]
    lo=min(r['val_total'] for r in rows);hi=max(r['val_total'] for r in rows)
    points=' '.join(f'{50+700*r["step"]/rows[-1]["step"]:.1f},{260-210*(r["val_total"]-lo)/max(hi-lo,1e-8):.1f}' for r in rows)
    (out/'validation_curve.svg').write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="320"><rect width="800" height="320" fill="white"/><text x="40" y="25">RSSM validation loss ({lo:.4f} to {hi:.4f})</text><polyline points="{points}" fill="none" stroke="blue"/><text x="40" y="300">Training steps: 0 to {rows[-1]["step"]}</text></svg>')
    write_json(out/'stage_status.json',dict(status='COMPLETED',best_step=ckpt['step'],physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],test_scenes=[e['scene_id'] for e,a in ds.episodes],prediction_seconds=float(batch['condition']['dt'].sum())))
    print('Phase 1 completed',flush=True)


if __name__=='__main__':main()
