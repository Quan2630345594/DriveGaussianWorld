"""Fixed-rule, prior-only qualitative comparison on every log in a split."""
import argparse
import os
from pathlib import Path
import torch,numpy as np
from torch.utils.data import default_collate
from PIL import Image,ImageDraw
from drive_gaussian_world.common import configure_runtime,move_to,write_json
from drive_gaussian_world.train import load_model
from drive_gaussian_world.data.windows import DrivingWindows


def visualize(checkpoint,output,split='val',device='cuda:0'):
    selected=configure_runtime(42,2,device)
    if selected.type=='cuda':
     if not os.environ.get('CUDA_VISIBLE_DEVICES') or len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))!=1:raise ValueError('Set CUDA_VISIBLE_DEVICES to exactly one GPU')
     torch.cuda.set_per_process_memory_fraction(.15,selected)
    model,c=load_model(checkpoint,selected);cfg=c['config'];ds=DrivingWindows(cfg['dataset'],split,cfg['history'],cfg['horizon'])
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    for ei,(e,a) in enumerate(ds.episodes):
     # A fixed window near the middle of each log, independent of prediction quality.
     indices=[j for j,(episode,end) in enumerate(ds.windows) if episode==ei];j=indices[len(indices)//2]
     batch=move_to(default_collate([ds[j]]),selected);o=batch['observation'];act=batch['condition']['actions'];dt=batch['condition']['dt']
     if cfg.get('no_actions'):act=torch.zeros_like(act)
     with torch.inference_mode():
      torch.manual_seed(42);pred=model(o,act,dt,sample=False)
      altered=act.clone();altered[:,:,1]+=.3;changed=model(o,altered,dt,sample=False)
     frames=[]
     for t in range(cfg['horizon']):
      frame=Image.new('RGB',(1280,174),(15,23,38));draw=ImageDraw.Draw(frame)
      draw.text((8,5),f'{split}: {e["scene_id"]} | +{float(dt[0,:t+1].sum()):.2f}s | prior open-loop',fill='white')
      for k,(label,img) in enumerate([('True future',batch['target']['rgb'][0,t]),('Spatial RSSM',pred['rgb'][0,t]),('Persistence',o['rgb'][0,-1]),('Yaw +0.3 (no counterfactual truth)',changed['rgb'][0,t])]):
       draw.text((k*320+6,29),label,fill='white');im=Image.fromarray((img.cpu().numpy().transpose(1,2,0).clip(0,1)*255).astype(np.uint8));frame.paste(im.resize((320,107)),(k*320,52))
      frames.append(frame)
     frames[0].save(out/f'{split}_{ei}.gif',save_all=True,append_images=frames[1:],duration=300,loop=0)
     frames[-1].save(out/f'{split}_{ei}_preview.png')
     write_json(out/f'{split}_{ei}.json',dict(scene_id=e['scene_id'],anchor=int(batch['anchor'][0]),window_index=j,selection='middle window of log, fixed rule',mode='prior mean diagnostic',yaw_perturbation=.3))
    print(out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--device',default='cuda:0')
    visualize(**vars(p.parse_args()))
