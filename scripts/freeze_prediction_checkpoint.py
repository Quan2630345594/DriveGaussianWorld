"""Freeze a validation-selected deployment policy before independent evaluation."""
import argparse
from pathlib import Path
import torch
from drive_gaussian_world.common import sha256,write_json
from drive_gaussian_world.train import load_model


def freeze(checkpoint,output,reason,ego_mode='analytic'):
    output=Path(output)
    if output.exists():raise ValueError('freeze output already exists')
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    parent=sha256(checkpoint)
    saved['config']=dict(saved['config']);saved['config']['model_options']=dict(saved['config'].get('model_options',{}))
    saved['config']['model_options']['ego_mode']=ego_mode
    saved['release']={'parent_checkpoint_sha256':parent,'reason':reason,'selection_split':'val',
        'ego_mode':ego_mode,'note':'Ego policy only; state weights and image/geometry outputs unchanged.'}
    output.parent.mkdir(parents=True,exist_ok=True);temporary=output.with_suffix('.tmp.pt')
    torch.save(saved,temporary);temporary.replace(output)
    # Strict-load immediately; no GPU required.
    load_model(output,'cpu')
    write_json(output.with_suffix('.manifest.json'),{**saved['release'],'checkpoint_sha256':sha256(output),
        'training_dataset_sha256':saved['dataset_sha256'],'step':saved['step'],'model_options':saved['config']['model_options']})
    return str(output)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--reason',required=True);p.add_argument('--ego-mode',choices=['analytic','residual'],default='analytic')
    print(freeze(**vars(p.parse_args())))
