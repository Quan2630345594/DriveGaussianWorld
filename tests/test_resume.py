import torch
from drive_gaussian_world.train import train
from drive_gaussian_world.common import read_json

def test_stop_resume_matches_uninterrupted(dataset,tmp_path,monkeypatch):
    kwargs=dict(steps=4,batch_size=2,hidden=32,device='cpu',val_every=2)
    full=tmp_path/'full';split=tmp_path/'split'
    train(dataset,full,**kwargs)
    original=torch.optim.AdamW.step
    calls=[0]
    def stop_after_two(self,*a,**k):
        result=original(self,*a,**k);calls[0]+=1
        if calls[0]==2:(split/'STOP').touch()
        return result
    monkeypatch.setattr(torch.optim.AdamW,'step',stop_after_two)
    train(dataset,split,**kwargs)
    assert read_json(split/'status.json')['stop_reason']=='stop_requested'
    assert read_json(split/'status.json')['steps']==2
    (split/'STOP').unlink()
    monkeypatch.setattr(torch.optim.AdamW,'step',original)
    train(dataset,split,resume=True,**kwargs)
    a=torch.load(full/'last.pt',weights_only=True)
    b=torch.load(split/'last.pt',weights_only=True)
    for key in a['model']:torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)
    assert b['step']==4

def test_training_rejects_multiple_visible_gpus_before_allocation(dataset,tmp_path,monkeypatch):
    import pytest
    import drive_gaussian_world.train as module
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0,1')
    monkeypatch.setattr(module,'configure_runtime',lambda *a:torch.device('cuda:0'))
    with pytest.raises(ValueError,match='exactly one GPU'):
        module.train(dataset,tmp_path/'forbidden',device='cuda:0',steps=1)
    assert not (tmp_path/'forbidden').exists()
