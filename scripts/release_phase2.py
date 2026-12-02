"""Freeze the predeclared candidate, then score the independent date once.

Refuses output reuse, binds confirmation hashes and records the policy before
opening independent predictions. This entry point never trains or selects a seed.
"""
import argparse
import os
from pathlib import Path

from drive_gaussian_world.common import read_json, write_json, sha256


def release(confirmation, checkpoint, dataset, output):
    physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not physical_gpu or ',' in physical_gpu:
        raise ValueError('release evaluation requires exactly one authorized physical GPU')
    report = read_json(confirmation)
    if (report['status'] != 'CONFIRMED_ON_KNOWN_VALIDATION'
            or report['fixed_candidate_seed'] != 42 or report['ego_policy'] != 'analytic'
            or report['candidate_checkpoint_sha256'] != sha256(checkpoint)):
        raise ValueError('confirmation does not authorize this fixed candidate')
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)  # Never accidentally rescore or overwrite.
    write_json(out/'protocol.json', dict(
        confirmation_sha256=sha256(confirmation), parent_checkpoint_sha256=sha256(checkpoint),
        evaluation_dataset_sha256=sha256(Path(dataset)/'dataset.json'),
        fixed_seed=42, ego_policy='analytic', samples=5,
        policy='One frozen evaluation; no architecture/seed/ego tuning after scoring.',
        visualization='Every log, fixed middle window, all eight future steps.',
        physical_gpu=physical_gpu, memory_fraction=.15))
    from scripts.freeze_prediction_checkpoint import freeze
    from drive_gaussian_world.train import load_model
    from drive_gaussian_world.data.windows import DrivingWindows
    from drive_gaussian_world.evaluate import evaluate, verify_external_dataset
    from scripts.visualize_predictions import visualize
    import torch
    from torch.utils.data import DataLoader
    torch.set_num_threads(2)
    frozen = freeze(checkpoint, out/'model.pt',
                    'Predeclared seed42; paired confirmations17/303 passed on old validation. '
                    'Analytic ego predeclared; independent date not used for selection.')
    original, saved = load_model(checkpoint, 'cpu')
    deployed, release_saved = load_model(frozen, 'cpu')
    verify_external_dataset(dataset, release_saved, 'test')
    if saved['config']['seed'] != 42:
        raise ValueError('candidate seed mismatch')
    assert all(torch.equal(v, deployed.state_dict()[k]) for k,v in original.state_dict().items())
    batch = next(iter(DataLoader(DrivingWindows(saved['config']['dataset'], 'val', 4, 8), batch_size=1)))
    original.eval(); deployed.eval()
    with torch.inference_mode():
        args = (batch['observation'], batch['condition']['actions'], batch['condition']['dt'])
        before = original(*args, sample=False); after = deployed(*args, sample=False)
    unchanged = {key:torch.equal(before[key], after[key]) for key in ('rgb','tokens','mask_logits')}
    if not all(unchanged.values()):
        raise ValueError('ego policy changed image/geometry outputs')
    write_json(out/'freeze_verification.json', dict(strict_load=True, weights_identical=True,
               old_validation_output_identical=unchanged, checkpoint_sha256=sha256(frozen)))
    del original, deployed, before, after, batch
    torch.cuda.set_per_process_memory_fraction(.15, 0)
    evaluate(dataset, frozen, out/'independent_metrics.json', split='test', batch_size=16,
             device='cuda:0', samples=5, seed=42, external=True)
    visualize(frozen, out/'visualizations', split='test', device='cuda:0', dataset=dataset, external=True)
    write_json(out/'status.json', dict(status='COMPLETED',checkpoint_sha256=sha256(frozen)))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    for key in ('confirmation','checkpoint','dataset','output'):
        parser.add_argument('--'+key, required=True)
    release(**vars(parser.parse_args()))
