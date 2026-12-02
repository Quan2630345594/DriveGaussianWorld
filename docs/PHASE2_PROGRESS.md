# Phase 2 milestone: reproducible evidence complete

Updated 2026-12-03 after the 22:37 UTC heartbeat. The authorized study is complete. **Do not restart training or rescore the independent date.** Publication and server synchronization are the final delivery steps; pause the existing `rssm` heartbeat after verifying them. Historical development state remains in Git and all formal `runs/` artifacts.

## Completed evidence

- Training-only motion audit excluded0093. Quality dataset:15 train logs,6,224frames,6,059windows; validation unchanged at2logs/416windows. Hash: `07b7cba73137db70902528e091e2327bbbc3f59827543e275f1bc5697de99a52`.
- Hybrid decoder combines observed DGGT depth projection and historical texture sampling. RSSM h256/z64, history4/horizon8,32×96RGB,757,612parameters. It is not full Dreamer RL.
- Seed42 main and two matched-capacity ablations all completed6000steps:18.10575dB full,16.99473 noGeometry,17.91722 noFutureMotion. Geometry removal also removes the physical prior and implicit extra history, and changes auxiliary difficulty. No isolated DGGT causality claim. NoGeometry fold0.2231% exceeds the0.2% criterion and is retained as a negative result.
- Paired hybrid/V2 seeds17/303 both completed6000steps. Gains:0.79018/1.01664dB; seed42 development gain0.95033dB. Mean gain0.91905±0.11643dB, descriptive only. Each pair improves BOTH-logL1, and hybrid's two sampling fields have zero measured folds.
- All8steps of fixed middle windows of BOTH validation logs were reviewed against their same-seedV2. Relative tearing criterion passed, but blur, wrong building/signage content and occlusion errors remain. No absolute high-fidelity claim.
- `runs/phase2_confirmation.json` is `CONFIRMED_ON_KNOWN_VALIDATION`. It validates seeds, configurations, data/split/checkpoint hashes and exact-checkpoint visual reviews. Public copy: `docs/experiments/phase2_confirmation/summary.json`. Seed42 participated in development; only17/303 are additional confirmations, not three blind replications.

## Frozen release: independent data already scored

`runs/phase2_release_20261203/` is COMPLETED and archived locally/on server. The fixed seed42 and analytic ego policy were frozen BEFORE scoring. Parent hash: `491403f6b19fc337648e6565aa80dae6d87673ad1e06eb29c3bc90990b61293d`.

Release SHA256: `b176ab38266792e761ce3e4aefadb3998288ab5a2ed6716a36cfe2d5993e7c42`. Only ego policy configuration changed; strict load, identical state weights and identical old-validation RGB/tokens/mask logits were verified. EgoADE is analytic, not learned residual superiority.

New KITTI `2011_09_30_drive_0016_sync`:279frames,268windows, evaluated ONCE with no subsequent tuning:

| Condition | PSNR dB | RGB L1 | Analytic egoADE m |
|---|---:|---:|---:|
| Given future logged motion |21.180575|0.054535|0.061163|
| No future motion labels |21.150155|0.054740|0.073921|
| Static depth projection |18.024190|0.079966|0.061163|
| Persistence |16.188403|0.091747|0.061163|

**Sampling distinction:** independent RGB metrics use the first fixed-seed42 stochastic prior rollout in `evaluate`; extra4samples only provide trajectory statistics. The two conditions do not share the same latent draw. Therefore the small0.0304dB difference includes sampling variation and does not isolate action contribution. Old-validation pair tables instead use mean-prior diagnosis. Fixed-window GIFs also use mean prior and are not the metric's stochastic sample. No best-of-K image selection occurred.

All8steps of the new log's fixed middle window were inspected: road advancement improves over persistence, but distant texture/lane errors remain. Learned Gaussian distance1.756528m is against DGGT pseudo-labels, not independent3Dtruth. IndependentV2 was NOT evaluated; do not claim the new date beatsV2. This date is NOW KNOWN and cannot be reused as an untouched development set. It is a KITTI date/log holdout, not cross-dataset generalization, nor guaranteed unseen by pretrained DGGT.

Public protocol, freeze manifest/check, metrics, GIF and review: `docs/experiments/phase2_release/`. `scripts/release_phase2.py` rejects existing outputs, wrong candidate hashes and multiple visible GPUs. No remaining GPU work.

## Precision and verification

Real cached data, each precision12steps/batch2/h256/history4/horizon8: initial FP16 scale65536 raised on nonfinite gradients. Before-fix logs are retained. AMP-only handling now lets GradScaler skip/back off BEFORE clipping; FP32/BF16 nonfinite gradients still fail. Fixed FP16:11updates+1overflow skip, scale32768. BF16:12updates/0skips. All formal results remain FP32 and unchanged; no long-run AMP convergence claim. Temporary smoke weights are fixtures and removed after saving evidence, unlike formal experiments.

Full suite74tests passed locally/server after default-recipe and AMP changes;3 additional release-guard tests passed on both hosts,77total. Checks cover overflow recovery, stale candidate/multiple GPUs/output reuse, confirmation provenance, cache causality/resume and existing contracts. Own temporary fixture directories are cleaned after testing. CUDA torch2.4.1+cu124 retained; no CPU-only packages installed.

README/default recipe/RSSM.md/PHASE2_RESULTS.md now describe the final hybrid. HistoricalV2 recipe: `configs/spatial_v2.json`. The only core Word files are World_Model.docx and DGGT_Frontend.docx, each4pages, rendered with the bundled runtime and every final page visually inspected. Native equations/styles retained; final hashes in publication_checks.json. Documents skill applied.

## Resources and artifacts

All GPU work was serial, at most ONE physical GPU5, `CUDA_VISIBLE_DEVICES=5`, internal `cuda:0`. Never use oldGPU2. Allocator fraction0.15 for training/evaluation and0.35 for caching is not a reservation. Shared load affected seed303 wall time; do not use it for a fair architecture latency ranking.

Local: `/home/vb/Documents/ChatGPT/DriveGaussianWorld`. Server: `114.214.215.13:/home/tiger/Disk/DriveGaussianWorld`. Python: `/home/tiger/ProgramFiles/miniconda3/envs/parkings/bin/python`. Use `PYTHONNOUSERSITE=1 PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`.

Original raw28.02GB+independent0.9887GB remains below50GB. Original7,915DGGTframes and independent279frames are fully cached; no downloads pending. Independent cache hash: `c97abacc3ab19a0382448857e384a953faa51ea391913208ed4fc5ec521148cc`; frontend hash: `352652738a5480b8d3ee9dd521ce07b528e5a297bd3feca4d07427dac6d87def`.

Preserve ALL formal checkpoints/logs, including rejected multiscale/sharp/projective/color-fill trials and old partial600/1400step ablations. Do not resume old STOP roots. Main hybrid, seeds17/303, cleanV2 and release directories are archived locally/server. Large weights/data remain excluded from Git; public JSON, curves, GIFs and reviews are committed.

## Publication and automation

User authorized push. Local master→origin main: `Quan2630345594/DriveGaussianWorld`. Publish only explicit own paths. Server has unrelated staged **D LICENSE** and **A output/.gitkeep**: leave both untouched and uncommitted. Sync only own paths via bundle+tar, explicit staging, fetch bundle and soft reset; verify those two extras alone remain.

On completion pause existing `rssm`, preserving prompt/name/schedule/target thread. Do not create a new automation or archive this chat. If a queued old heartbeat arrives afterward, inspect this handoff and remain quiet; do not restart experiments. Last quota49%5h/23%weekly, ordinary usage allowed; no reset credits used.

Limits remain short0.83s horizon, low resolution, few logs, pseudo-geometry, foreground/occlusion errors, no closed loop/full Dreamer/cross-dataset claim. A future phase needs a NEW data/selection protocol rather than retuning this published holdout.
