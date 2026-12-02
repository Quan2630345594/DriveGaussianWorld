"""Guard against release claims from incomplete, mislabeled or unreviewed evidence."""
import pytest
from drive_gaussian_world.common import write_json,sha256
from scripts.summarize_seed_confirmation import summarize


def evidence(root,seed,hybrid):
    root.mkdir(parents=True)
    (root/'best.pt').write_bytes(f'{seed}-{hybrid}'.encode());digest=sha256(root/'best.pt')
    options=dict(decoder='projective' if hybrid else 'spatial',stochastic=64)
    if hybrid:options['hybrid_fill']=True
    cfg=dict(dataset='known_data',seed=seed,hidden=256,history=4,horizon=8,batch_size=16,steps=6000,lr=.0003,precision='fp32',val_every=200,patience=8,min_delta=.0005,max_seconds=1800,no_geometry=False,no_actions=False,model_options=options)
    write_json(root/'config.json',cfg);write_json(root/'training_summary.json',dict(seed=seed,status='COMPLETED',checkpoint_sha256=digest))
    write_json(root/'validation_diagnosis.json',dict(split='val',checkpoint_sha256=digest,dataset_sha256='same_data',windows=416,scenes={'log1':{'prior_l1':.08 if hybrid else .1}},metrics=dict(prior_psnr=18. if hybrid else 17.,prior_l1=.08 if hybrid else .1,prior_gradient_l1=.06 if hybrid else .07,flow_fold_fraction=0.)))
    return digest


def setup_pairs(tmp_path):
    main=tmp_path/'main';base=tmp_path/'base';r17=tmp_path/'s17';r303=tmp_path/'s303'
    for seed,root,baseline in [(42,main,base),(17,r17,r17/'v2'),(303,r303,r303/'v2')]:
        a=evidence(root/'projective',seed,True);b=evidence(baseline,seed,False)
        write_json(root/'visual_review/decision.json',dict(relative_visual_pass=True,all_future_steps=True,reviewed_logs=['log1'],checkpoint_sha256=a,matched_baseline_checkpoint_sha256=b))
    return dict(seed42=main,baseline42=base,seed17=r17,seed303=r303,output=tmp_path/'result.json')


def test_missing_seed_cannot_confirm(tmp_path):
    args=setup_pairs(tmp_path);args['seed303']=tmp_path/'absent'
    r=summarize(**args)
    assert r['status']=='INCOMPLETE' and r['candidate_checkpoint_sha256'] is None


def test_visual_review_must_bind_exact_checkpoint(tmp_path):
    args=setup_pairs(tmp_path)
    assert summarize(**args)['status']=='CONFIRMED_ON_KNOWN_VALIDATION'
    write_json(args['seed17']/'visual_review/decision.json',dict(relative_visual_pass=True,all_future_steps=True,reviewed_logs=['log1'],checkpoint_sha256='wrong',matched_baseline_checkpoint_sha256='wrong'))
    assert summarize(**args)['status']=='REJECTED'


def test_mislabeled_seed_rejected(tmp_path):
    args=setup_pairs(tmp_path)
    from drive_gaussian_world.common import read_json
    p=args['seed17']/'projective/config.json';cfg=read_json(p);cfg['seed']=303;write_json(p,cfg)
    with pytest.raises(ValueError,match='mislabeled'):summarize(**args)


def test_test_split_cannot_be_used_for_confirmation(tmp_path):
    args=setup_pairs(tmp_path)
    from drive_gaussian_world.common import read_json
    p=args['seed303']/'projective/validation_diagnosis.json';d=read_json(p);d['split']='test';write_json(p,d)
    with pytest.raises(ValueError,match='validation only'):summarize(**args)
