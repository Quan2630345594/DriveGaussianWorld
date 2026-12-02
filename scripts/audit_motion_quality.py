"""Audit motion consistency and optionally create a train-only filtered dataset view.

The source cache is immutable. Views link existing episodes and preserve validation
and test logs exactly; no DGGT recomputation or future geometry interpolation.
"""
import argparse
from pathlib import Path
import os
import numpy as np
from drive_gaussian_world.common import read_json, write_json, sha256


def audit(dataset,output,view=None):
    root=Path(dataset).resolve();index=read_json(root/'dataset.json');rows=[];excluded=[]
    # Predeclared gross-corruption thresholds, not tuned on validation metrics.
    for episode in index['episodes']:
        with np.load(root/episode['path'],allow_pickle=False) as a:
            speed=a['speed'];dt=a['dt'];ego=a['ego_delta'];actions=a['actions']
            position_speed=np.linalg.norm(ego[:,:2],axis=-1)/dt
            mismatch=np.abs(position_speed-(speed[:-1]+speed[1:])*.5)
            gross=float((mismatch>5).mean())
            row=dict(scene_id=episode['scene_id'],split=episode['split'],transitions=len(dt),
                     speed_mismatch_median=float(np.median(mismatch)),speed_mismatch_p99=float(np.quantile(mismatch,.99)),
                     gross_mismatch_fraction=gross,max_acceleration=float(np.abs(actions[:,0]).max()))
            row['train_exclude']=episode['split']=='train' and gross>.05
            if row['train_exclude']:excluded.append(episode['scene_id'])
            rows.append(row)
    report=dict(source_dataset_sha256=sha256(root/'dataset.json'),episodes=rows,excluded_train_scenes=excluded,
        policy={'gross_speed_mismatch_m_s':5,'exclude_log_if_fraction_above':.05,'eligible_split':'train'},
        caveats=['Position and speed are correlated OXTS measurements, not independent ground truth.',
                 'This detects gross consistency failures, not all localization errors. Validation/test are never filtered.'])
    write_json(output,report)
    if view:
        destination=Path(view).resolve();destination.mkdir(parents=True,exist_ok=True)
        if (destination/'dataset.json').exists():raise ValueError('view already exists; choose a new output')
        for p in root.iterdir():
            if p.name=='dataset.json' or p.is_dir():continue
            os.link(p,destination/p.name)
        revised=dict(index);revised['episodes']=[e for e in index['episodes'] if e['scene_id'] not in excluded]
        revised['quality_view']={'source_dataset_sha256':report['source_dataset_sha256'],
            'excluded_train_scenes':excluded,'policy':report['policy'],'source_dataset':str(root)}
        write_json(destination/'dataset.json',revised)
        report['view_dataset_sha256']=sha256(destination/'dataset.json');write_json(output,report)
    print(report,flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--output',required=True);p.add_argument('--view')
    audit(**vars(p.parse_args()))
