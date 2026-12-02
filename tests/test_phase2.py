import json
import numpy as np
import pytest
from drive_gaussian_world.common import read_json,write_json,sha256
from drive_gaussian_world.data.schema import validate_dataset
from scripts.audit_motion_quality import audit


def test_motion_quality_view_excludes_train_only_without_mutating_source(dataset,tmp_path):
    before=sha256(dataset/'dataset.json')
    for split in ('train','val','test'):
        path=dataset/f'{split}.npz'
        with np.load(path) as f:a=dict(f)
        a['ego_delta'][:,:2]=100
        np.savez_compressed(path,**a)
    index=read_json(dataset/'dataset.json')
    for e in index['episodes']:e['sha256']=sha256(dataset/e['path'])
    write_json(dataset/'dataset.json',index);before=sha256(dataset/'dataset.json')
    report=audit(dataset,tmp_path/'audit.json',tmp_path/'view')
    assert report['excluded_train_scenes']==['train']
    revised=read_json(tmp_path/'view/dataset.json')
    assert {e['scene_id'] for e in revised['episodes']}=={'val','test'}
    assert sha256(dataset/'dataset.json')==before
    for e in revised['episodes']:assert sha256(tmp_path/'view'/e['path'])==e['sha256']


def test_evaluation_only_is_valid_but_cannot_train(dataset,tmp_path):
    from drive_gaussian_world.train import train
    index=read_json(dataset/'dataset.json');index['evaluation_only']=True
    index['episodes']=[e for e in index['episodes'] if e['split']=='test']
    write_json(dataset/'dataset.json',index)
    validate_dataset(dataset)
    with pytest.raises(ValueError,match='evaluation-only'):
        train(dataset,tmp_path/'train',device='cpu')
    index['episodes'][0]['split']='train';write_json(dataset/'dataset.json',index)
    with pytest.raises(ValueError):validate_dataset(dataset)


def test_external_evaluation_refuses_overlap_and_frontend_changes(dataset,tmp_path):
    import os
    from drive_gaussian_world.evaluate import verify_external_dataset
    source=read_json(dataset/'dataset.json')
    for e in source['episodes']:e['geometry_source']='dggt'
    write_json(dataset/'dataset.json',source)
    protocol=dict(checkpoint_sha256='fixed',width=280,context=4,precision='bf16')
    write_json(dataset/'protocol.json',protocol)
    target=tmp_path/'external';target.mkdir()
    e=dict(source['episodes'][-1]);e['scene_id']='independent'
    os.link(dataset/e['path'],target/e['path'])
    write_json(target/'dataset.json',dict(schema_version=1,scenario='road_driving',evaluation_only=True,episodes=[e]))
    write_json(target/'protocol.json',protocol)
    saved={'config':{'dataset':str(dataset)},'dataset_sha256':sha256(dataset/'dataset.json')}
    # Stub expensive episode audit: this test targets overlap/protocol checks.
    import drive_gaussian_world.data.schema as schema
    # Use monkeypatch below so it is restored automatically.
    from unittest.mock import patch
    with patch.object(schema,'validate_dataset',return_value=[]):
        verify_external_dataset(target,saved,'test')
        write_json(target/'protocol.json',{**protocol,'width':518})
        with pytest.raises(ValueError,match='frontend mismatch'):verify_external_dataset(target,saved,'test')
        write_json(target/'protocol.json',protocol)
        index=read_json(target/'dataset.json');index['episodes'][0]['scene_id']='train';write_json(target/'dataset.json',index)
        with pytest.raises(ValueError,match='overlaps'):verify_external_dataset(target,saved,'test')


def test_analytic_ego_policy_matches_motion_baseline_and_does_not_change_rgb(dataset):
    import torch
    from torch.utils.data import default_collate
    from drive_gaussian_world.models.rssm import RSSMWorldModel
    from drive_gaussian_world.evaluate import baseline
    from drive_gaussian_world.data.windows import DrivingWindows
    batch=default_collate([DrivingWindows(dataset)[0]])
    batch['condition']['actions'][:,:,1]=.2
    model=RSSMWorldModel(32,stochastic=8,decoder='multiscale')
    with torch.inference_mode():
        learned=model(batch['observation'],**batch['condition'],sample=False)
        model.ego_mode='analytic'
        analytic=model(batch['observation'],**batch['condition'],sample=False)
    torch.testing.assert_close(analytic['ego'],baseline(batch)['ego'])
    torch.testing.assert_close(learned['rgb'],analytic['rgb'])
    torch.testing.assert_close(learned['tokens'],analytic['tokens'])


def test_lidar_audit_uses_each_episode_date(dataset,tmp_path):
    from PIL import Image
    from drive_gaussian_world.data.audit import lidar_diagnostic
    date='2011_09_30';scene=date+'_drive_0016_sync';raw=tmp_path/'raw';cal=raw/date;cal.mkdir(parents=True)
    # 50 px focal length, 0.5 m stereo baseline, identity LiDAR/camera transform.
    (cal/'calib_cam_to_cam.txt').write_text('R_rect_00: 1 0 0 0 1 0 0 0 1\nP_rect_02: 50 0 48 0 0 50 16 0 0 0 1 0\nP_rect_03: 50 0 48 -25 0 50 16 0 0 0 1 0\n')
    (cal/'calib_velo_to_cam.txt').write_text('R: 1 0 0 0 1 0 0 0 1\nT: 0 0 0\n')
    image_path=cal/scene/'image_02/data/0000000000.png';image_path.parent.mkdir(parents=True)
    Image.new('RGB',(96,32)).save(image_path)
    path=cal/scene/'velodyne_points/data/0000000000.bin';path.parent.mkdir(parents=True)
    np.array([[-18.,-4.8,20.,1.]]*3,np.float32).tofile(path)
    index=read_json(dataset/'dataset.json');e=dict(index['episodes'][-1]);e['scene_id']=scene;e['sources']='test.sources.json'
    write_json(dataset/'test.sources.json',{'frames':[{'left':str(image_path.relative_to(raw))}]*10})
    write_json(dataset/'dataset.json',{**index,'episodes':[e],'evaluation_only':True})
    report=lidar_diagnostic(dataset,raw,frame_stride=2)
    assert report['episodes'][0]['matched_grid_patches']==1
    assert report['episodes'][0]['patch_depth_mae_m']==0


def test_bounded_appearance_and_gradient_loss():
    import torch
    from drive_gaussian_world.models.spatial import MultiscaleDecoder
    from drive_gaussian_world.models.rssm import image_gradient_loss
    head=MultiscaleDecoder(32,appearance_scale=.15)
    with torch.no_grad():
        head.up_full[-1].bias[2:5]=10
        head.up_full[-1].bias[5]=10
    anchor=torch.full((1,3,32,96),.3)
    result,_=head(torch.zeros(1,32),anchor,anchor,torch.zeros(1,4),torch.zeros(1,64,16),torch.zeros(1,64))
    assert (result-anchor).abs().max()<=.150001
    assert image_gradient_loss(anchor,anchor)==0
    target=anchor.clone();target[...,::2]=.7
    assert image_gradient_loss(anchor,target)>0
