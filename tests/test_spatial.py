import torch
import pytest
from torch.utils.data import default_collate
from drive_gaussian_world.data.windows import DrivingWindows
from drive_gaussian_world.models.rssm import RSSMWorldModel
from drive_gaussian_world.models.spatial import SpatialDecoder


def test_spatial_warp_identity_and_flow_gradient():
    decoder=SpatialDecoder(32)
    anchor=torch.rand(2,3,32,96)
    image,flow=decoder(torch.randn(2,32),anchor,anchor,torch.zeros(2,4))
    torch.testing.assert_close(image,anchor,atol=1e-5,rtol=1e-5)
    assert flow.abs().max()==0
    target=torch.roll(anchor,1,-1)
    (image-target).square().mean().backward()
    assert decoder.decoder[-1].weight.grad[:2].abs().sum()>0


@pytest.mark.parametrize('decoder',['spatial','multiscale'])
def test_open_loop_spatial_training_is_causal_and_has_gradients(dataset,decoder):
    batch=default_collate([DrivingWindows(dataset)[0]])
    batch['observation']['rgb']=torch.rand_like(batch['observation']['rgb'])
    batch['target']['rgb']=torch.rand_like(batch['target']['rgb'])
    model=RSSMWorldModel(32,stochastic=8,decoder=decoder,open_loop_weight=1.,rgb_weight=2.,flow_weight=.05)
    loss,logs=model.training_loss(batch['observation'],**batch['condition'],target=batch['target'])
    assert 'open_loop_reconstruction' in logs
    loss.backward()
    head=model.spatial_decoder.up_full if decoder=='multiscale' else model.spatial_decoder.decoder
    assert head[-1].weight.grad.abs().sum()>0
    assert model.prior[-1].weight.grad.abs().sum()>0
    with torch.inference_mode():
        before=model(batch['observation'],**batch['condition'],sample=False)
        batch['target']['rgb'].fill_(0);batch['target']['tokens'].fill_(10)
        after=model(batch['observation'],**batch['condition'],sample=False)
    for key in before:torch.testing.assert_close(before[key],after[key],rtol=0,atol=0)


def test_historical_controls_are_observed_transitions_only(dataset):
    ds=DrivingWindows(dataset,history=3,horizon=4)
    # Distinct transitions expose off-by-one errors that constant controls hide.
    a=ds.episodes[0][1]
    a['actions'][:]=torch.arange(a['actions'].size).reshape(a['actions'].shape).numpy()
    a['dt'][:]=torch.arange(len(a['dt'])).numpy()+1
    b=ds[1]
    torch.testing.assert_close(b['observation']['history_actions'],torch.tensor([[2.,3.],[4.,5.]]))
    torch.testing.assert_close(b['observation']['history_dt'],torch.tensor([2.,3.]))
    assert b['observation']['history_actions'].shape==(2,2)
    assert b['observation']['history_dt'].shape==(2,)
    # Future-condition mutation cannot change historical input tensors.
    original=b['observation']['history_actions'].clone()
    b['condition']['actions'].fill_(100)
    torch.testing.assert_close(b['observation']['history_actions'],original)


def test_flow_regularizer_penalizes_folded_inverse_mapping():
    from drive_gaussian_world.models.spatial import flow_regularizer
    identity=torch.zeros(1,1,2,32,96)
    assert flow_regularizer(identity)==0
    folded=identity.clone()
    folded[:,:,0]=-2*torch.arange(96)[None,None,None,:]
    assert flow_regularizer(folded)>5


def test_multiscale_geometry_mask_and_causal_gradient(dataset):
    batch=default_collate([DrivingWindows(dataset)[0]])
    batch['observation']['rgb']=torch.rand_like(batch['observation']['rgb'])
    batch['target']['rgb']=torch.rand_like(batch['target']['rgb'])
    model=RSSMWorldModel(32,stochastic=8,decoder='multiscale',open_loop_weight=1.,flow_weight=.05)
    loss,_=model.training_loss(batch['observation'],**batch['condition'],target=batch['target'])
    loss.backward()
    assert model.spatial_decoder.up_full[-1].weight.grad.abs().sum()>0
    # Invalid geometric features cannot enter the spatial branch.
    from drive_gaussian_world.models.spatial import MultiscaleDecoder
    head=MultiscaleDecoder(32)
    torch.nn.init.normal_(head.up_full[-1].weight,std=.01)
    rgb=batch['observation']['rgb'][:,-1];f=torch.randn(1,32);motion=torch.zeros(1,4)
    geom=batch['observation']['tokens'][:,-1];mask=torch.zeros(1,64)
    a,_=head(f,rgb,rgb,motion,geom,mask)
    b,_=head(f,rgb,rgb,motion,geom+100,mask)
    torch.testing.assert_close(a,b)
