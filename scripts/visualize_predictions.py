"""Fixed-rule, prior-only qualitative comparison on every log in a split."""
import argparse
import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import default_collate
from PIL import Image,ImageDraw
from drive_gaussian_world.common import configure_runtime,move_to,write_json,sha256
from drive_gaussian_world.train import load_model
from drive_gaussian_world.data.windows import DrivingWindows
from drive_gaussian_world.evaluate import verify_external_dataset


def visualize(checkpoint,output,split='val',device='cuda:0',dataset=None,external=False):
    selected=configure_runtime(42,2,device)
    if selected.type=='cuda':
        if not os.environ.get('CUDA_VISIBLE_DEVICES') or ',' in os.environ['CUDA_VISIBLE_DEVICES']:
            raise ValueError('Set CUDA_VISIBLE_DEVICES to exactly one GPU')
        torch.cuda.set_per_process_memory_fraction(.15,selected)
    model,saved=load_model(checkpoint,selected);cfg=saved['config']
    dataset=dataset or cfg['dataset']
    if external:verify_external_dataset(dataset,saved,split)
    elif sha256(Path(dataset)/'dataset.json')!=saved['dataset_sha256']:
        raise ValueError('checkpoint dataset mismatch; independent data requires --external')
    ds=DrivingWindows(dataset,split,cfg['history'],cfg['horizon'])
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    for episode,(entry,arrays) in enumerate(ds.episodes):
        # Middle of EVERY log, independent of prediction quality.
        indices=[j for j,(ei,end) in enumerate(ds.windows) if ei==episode]
        window=indices[len(indices)//2]
        batch=move_to(default_collate([ds[window]]),selected)
        observation=batch['observation'];actions=batch['condition']['actions'];dt=batch['condition']['dt']
        if cfg.get('no_actions'):actions=torch.zeros_like(actions)
        with torch.inference_mode():
            prediction=model(observation,actions,dt,sample=False)
            changed=actions.clone();changed[:,:,1]+=.3
            perturbed=model(observation,changed,dt,sample=False)
        frames=[]
        for t in range(cfg['horizon']):
            columns=[('True future',batch['target']['rgb'][0,t])]
            if 'projective_prior_rgb' in prediction:
                columns.append(('Geometry removed (anchor)' if cfg.get('no_geometry') else 'Static DGGT (holes held)',prediction['projective_prior_rgb'][0,t]))
            columns.extend([(model.decoder_kind+(' no geometry' if cfg.get('no_geometry') else '')+(' no future motion' if cfg.get('no_actions') else '')+' RSSM',prediction['rgb'][0,t]),
                ('Persistence',observation['rgb'][0,-1]),
                ('Yaw +0.3 (no counterfactual truth)',perturbed['rgb'][0,t])])
            frame=Image.new('RGB',(320*len(columns),174),(15,23,38));draw=ImageDraw.Draw(frame)
            label='external test' if external else split
            draw.text((8,5),f'{label}: {entry["scene_id"]} | +{float(dt[0,:t+1].sum()):.2f}s | prior open-loop',fill='white')
            for k,(title,rgb) in enumerate(columns):
                draw.text((k*320+6,29),title,fill='white')
                pixels=(rgb.cpu().numpy().transpose(1,2,0).clip(0,1)*255).astype(np.uint8)
                frame.paste(Image.fromarray(pixels).resize((320,107)),(k*320,52))
            frames.append(frame)
        frames[0].save(out/f'{split}_{episode}.gif',save_all=True,append_images=frames[1:],duration=300,loop=0)
        frames[-1].save(out/f'{split}_{episode}_preview.png')
        write_json(out/f'{split}_{episode}.json',dict(scene_id=entry['scene_id'],anchor=int(batch['anchor'][0]),
            window_index=window,selection='middle window of every log, fixed rule',mode='prior mean diagnostic',
            decoder=model.decoder_kind,no_geometry=cfg.get('no_geometry',False),no_future_motion=cfg.get('no_actions',False),yaw_perturbation=.3,external=external,checkpoint_sha256=sha256(checkpoint),
            dataset_sha256=sha256(Path(dataset)/'dataset.json')))
    print(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--split',choices=['val','test'],default='val');parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--dataset');parser.add_argument('--external',action='store_true')
    visualize(**vars(parser.parse_args()))
