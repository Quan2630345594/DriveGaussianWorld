import torch
import pytest
from torch.utils.data import default_collate
from drive_gaussian_world.models.projective import depth_and_intrinsics,project_image
from drive_gaussian_world.models.rssm import RSSMWorldModel
from drive_gaussian_world.data.windows import DrivingWindows


def plane_tokens():
    yy,xx=torch.meshgrid((torch.arange(4)+.5)/4,(torch.arange(16)+.5)/16,indexing='ij')
    tokens=torch.zeros(1,64,16);tokens[:,:,2]=.5
    tokens[:,:,0]=((xx-.5)/.6*.5).flatten();tokens[:,:,1]=((yy-.5)/2*.5).flatten()
    tokens[:,:,7:10]=.01;tokens[:,:,10]=1
    return tokens,torch.ones(1,64,dtype=torch.bool)


@pytest.mark.parametrize('samples',[1,3])
def test_ray_fit_and_identity_projection(samples):
    tokens,mask=plane_tokens();depth,k,valid=depth_and_intrinsics(tokens,mask,32,96)
    torch.testing.assert_close(k,torch.tensor([[.6,2.,.5,.5]]))
    torch.testing.assert_close(depth,torch.full_like(depth,20.))
    assert valid.all()
    image=torch.rand(1,3,32,96)
    result,support=project_image(image,tokens,mask,torch.zeros(1,3),samples=samples)
    torch.testing.assert_close(image,result,atol=2e-5,rtol=2e-5)
    assert support.min()==1
    _,none=project_image(image,tokens,torch.zeros_like(mask),torch.zeros(1,3))
    assert none.sum()==0


def test_forward_translation_expands_static_scene():
    tokens,mask=plane_tokens();image=torch.zeros(1,3,32,96);image[:,:,:,20:23]=1
    output,support=project_image(image,tokens,mask,torch.tensor([[2.,0.,0.]]))
    xs=torch.arange(96,dtype=torch.float32)
    original=(image.sum((0,1,2))*xs).sum()/image.sum()
    moved=(output.sum((0,1,2))*xs).sum()/output.sum()
    assert moved<original-2
    assert torch.isfinite(output).all()


@pytest.mark.parametrize('hybrid',[False,True])
def test_projective_rssm_backward_and_future_isolation(dataset,hybrid):
    batch=default_collate([DrivingWindows(dataset)[0]])
    tokens,mask=plane_tokens()
    batch['observation']['tokens'][:]=tokens[:,None]
    batch['observation']['rgb']=torch.rand_like(batch['observation']['rgb'])
    batch['target']['rgb']=torch.rand_like(batch['target']['rgb'])
    model=RSSMWorldModel(32,stochastic=8,decoder='projective',open_loop_weight=1.,gradient_weight=.5,flow_weight=.05,hybrid_fill=hybrid)
    loss,_=model.training_loss(batch['observation'],**batch['condition'],target=batch['target'])
    loss.backward()
    assert torch.isfinite(loss)
    assert model.spatial_decoder.refine[-1].weight.grad.abs().sum()>0
    with torch.inference_mode():
        before=model(batch['observation'],**batch['condition'],sample=False)
        batch['target']['rgb'].fill_(0)
        after=model(batch['observation'],**batch['condition'],sample=False)
    for k in before:torch.testing.assert_close(before[k],after[k])
    assert 'render_support' in before
    if hybrid:
        assert 'fallback_flow' in before and 'geometry_trust' in before
        assert before['geometry_trust'].min()>=0 and before['geometry_trust'].max()<=1


def test_no_geometry_keeps_learned_residual_warp_active():
    from drive_gaussian_world.models.projective import ProjectiveDecoder
    head=ProjectiveDecoder(32);image=torch.rand(1,3,32,96)
    prediction,_,_,_,_=head(torch.zeros(1,32),image,image,torch.zeros(1,4),torch.zeros(1,64,16),torch.zeros(1,64),torch.zeros(1,3))
    target=torch.roll(image,1,-1)
    (prediction-target).square().mean().backward()
    assert head.refine[-1].weight.grad[:2].abs().sum()>0


def test_visibility_blend_does_not_double_attenuate(monkeypatch):
    import drive_gaussian_world.models.projective as module
    image=torch.ones(1,3,32,96)
    support=torch.ones(1,1,32,96);support[:,:,:,48:]=0
    monkeypatch.setattr(module,'project_image',lambda *a,**k:(image*support,support))
    head=module.ProjectiveDecoder(32,normalize_visibility=True)
    with torch.no_grad():
        head.refine[-1].bias[0]=torch.atanh(torch.tensor(.5/4))
    _,_,color,visibility,_=head(torch.zeros(1,32),image,image,torch.zeros(1,4),torch.zeros(1,64,16),torch.ones(1,64),torch.zeros(1,3))
    boundary=(visibility>0.01)&(visibility<.99)
    assert boundary.any()
    torch.testing.assert_close(color[boundary.expand_as(color)],torch.ones_like(color[boundary.expand_as(color)]))


def test_hybrid_missing_projection_preserves_texture_and_learns_motion(monkeypatch):
    import drive_gaussian_world.models.projective as module
    image=torch.rand(1,3,32,96)
    monkeypatch.setattr(module,'project_image',lambda *a,**k:(torch.zeros_like(image),torch.zeros(1,1,32,96)))
    head=module.ProjectiveDecoder(32,projection_samples=3,normalize_visibility=True,hybrid_fill=True)
    output=head(torch.zeros(1,32),image,image,torch.zeros(1,4),torch.zeros(1,64,16),torch.ones(1,64),torch.zeros(1,3))
    torch.testing.assert_close(output[0],image,atol=1e-5,rtol=1e-5)
    assert output[6].sum()==0
    (output[0]-torch.roll(image,1,-1)).square().mean().backward()
    assert head.refine[-1].weight.grad[5:7].abs().sum()>0
