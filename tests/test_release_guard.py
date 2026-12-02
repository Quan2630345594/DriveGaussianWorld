"""Release entry must refuse unsafe reuse before touching independent predictions."""
import pytest
from drive_gaussian_world.common import write_json,sha256
from scripts.release_phase2 import release


def inputs(tmp_path):
    ckpt=tmp_path/'model.pt';ckpt.write_bytes(b'unopened-checkpoint')
    confirmation=tmp_path/'confirmation.json'
    write_json(confirmation,dict(status='CONFIRMED_ON_KNOWN_VALIDATION',fixed_candidate_seed=42,
                                ego_policy='analytic',candidate_checkpoint_sha256=sha256(ckpt)))
    return confirmation,ckpt


def test_release_refuses_multiple_gpus(tmp_path,monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','5,2')
    with pytest.raises(ValueError,match='exactly one'):
        release('unused','unused','unused',tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_release_rejects_stale_candidate(tmp_path,monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','5')
    c,k=inputs(tmp_path);k.write_bytes(b'replaced')
    with pytest.raises(ValueError,match='does not authorize'):
        release(c,k,'unused',tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_release_never_reuses_scored_directory(tmp_path,monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','5')
    c,k=inputs(tmp_path);out=tmp_path/'out';out.mkdir()
    (out/'independent_metrics.json').write_text('preserve')
    with pytest.raises(FileExistsError):release(c,k,'unused',out)
    assert (out/'independent_metrics.json').read_text()=='preserve'
