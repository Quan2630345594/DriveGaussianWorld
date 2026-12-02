"""Overflow must skip weights and recover, rather than poisoning clipping."""
import pytest
import torch
from drive_gaussian_world.train import optimizer_update


def test_scaler_overflow_skips_then_recovers():
    model=torch.nn.Linear(1,1,bias=False)
    optimizer=torch.optim.SGD(model.parameters(),lr=.1)
    scaler=torch.amp.GradScaler('cpu',init_scale=65536)
    before=model.weight.detach().clone()
    scaler.scale(model(torch.ones(1,1)).sum()).backward()
    model.weight.grad.fill_(float('inf'))
    norm,updated=optimizer_update(model,optimizer,scaler)
    assert norm is None and not updated
    assert torch.equal(before,model.weight) and scaler.get_scale()==32768
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(model(torch.ones(1,1)).sum()).backward()
    norm,updated=optimizer_update(model,optimizer,scaler)
    assert updated and norm==1.
    assert not torch.equal(before,model.weight)


def test_unscaled_nonfinite_still_fails():
    model=torch.nn.Linear(1,1,bias=False)
    optimizer=torch.optim.SGD(model.parameters(),lr=.1)
    model.weight.grad=torch.full_like(model.weight,float('nan'))
    with pytest.raises(RuntimeError,match='non-finite gradient'):
        optimizer_update(model,optimizer,torch.amp.GradScaler('cpu',enabled=False))
