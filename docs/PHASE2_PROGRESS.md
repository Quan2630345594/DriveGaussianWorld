# Phase 2: paired confirmation active, not complete

Latest update: 2026-12-03 after heartbeat21:37UTC. Continue the user's sustained development authorization until sufficient reproducible evidence. No subagents. Do not declare completion from a working pipeline or low quota. Historical process details are in Git; this document supersedes them.

## First checks

- Read Codex usage first. Last35% of5h used, reset timestamp1796254756, ordinary usage allowed. At~95%, create BOTH active-stage and study-root STOP; ensure last.pt saved and GPU work stopped. Keep heartbeat ACTIVE and resume after allowance reset. Never buy/use reset credits.
- Inspect processes/status before new GPU work. **Current seed303 study is ACTIVE**, details below. No duplicates.
- Project GPU work strictly serial, at most ONE physical GPU: **5**, CUDA_VISIBLE_DEVICES=5, internal cuda:0. OldGPU2 belongs to other users. Training/eval allocator cap.15; cache.35. These caps are not reservations.
- Server ssh114.214.215.13, project /home/tiger/Disk/DriveGaussianWorld; Python /home/tiger/ProgramFiles/miniconda3/envs/parkings/bin/python. Set PYTHONNOUSERSITE=1 PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2.
- Local /home/vb/Documents/ChatGPT/DriveGaussianWorld, .venv. Both environments retain CUDA torch2.4.1+cu124. No CPU-only install.
- rssm heartbeat ACTIVE every30min; quiet if unchanged, notify meaningful results/failure/input/completion only.

## Current ACTIVE seed303 — do not duplicate

Remote exec **82973**, GPU5only, hybrid then V2 SERIAL:

    CUDA_VISIBLE_DEVICES=5 ... python -u scripts/run_phase2_study.py --output runs/phase2_hybrid_s303_20261203 --seed 303 --projection-samples 3 --normalize-visibility --hybrid-fill --stages projective v2

Console runs/phase2_hybrid_s303_20261203.console.log; rootstatus in same named directory. Latest~step1600/6000 HYBRID, val .2174. V2 NOT started yet. Same model/loss/data/budget, no recipe change. Before launch GPU5 had external PID169393 using2618MiB,45,861MiBfree. User allows partial-card access; kept SAME GPU5/cap.15, did not move toGPU2 or touch external tasks. Combined board later4829MiB/97%util; this includes other task and is NOT project memory. Seed303 runtime affected by shared load, do not rank architecture latency across different load conditions. Watch cumulative1800s budget/earlystop; never silently extend it.

**NEXT after this pair exits:** archive both stages; build all-step sheets with scripts/compare_prediction_visuals.py against matching seed303V2, inspect BOTH logs/all8steps; write visual_review/decision.json with exact pairedcheckpoint hashes, reviewed_logs, relative_visual_pass and all_future_steps. Then run scripts/summarize_seed_confirmation.py across42/17/303. Only confirmed-oldval status allows explicit seed42/analytic freeze and new-date evaluation ONCE. Do not start another training model; no independent scores yet.

## Completed seed17 confirmation and reporting guard

S17 hybrid17.90034165dB/L1.08375955/gradient.06459077 vsV2 17.11016543/.09518336/.07116849: gain.79017622dB, BOTHlogL1lower; hybrid bothfold0. Parameters757612 vs740329 (~2.33%diff); measured training992.08/670.56s, peakallocator1693811712/810264064bytes (excludeDGGT/end-to-end). Allweights/logs/GIFs copied local/server. Fixedmiddlewindows all8steps BOTHlogs compared; no new major tearing vs matchingV2, but blur/building semantic/occlusion errors persist. Signed-by-evidence review under runs/phase2_hybrid_s17_20261203/visual_review/decision.json, copied server, public docs/experiments/phase2_confirmation/.

72tests local/server passed, including new reportgate tests. scripts/summarize_seed_confirmation.py validates true seed/config, checkpoint+report hashes, validation split only, matching dataset/scenes and paired/cross-seed recipe, finite metrics and checkpoint-bound visualreview. Missing seed/test split/stale review cannot produce confirmation. Current result **INCOMPLETE**, missing303; candidatehashNone, not final adoption. Partial raw report runs/phase2_confirmation_seed17_partial.json retained local/server and public summary. Seed42 was used for model development, only17/303 are preregistered additional confirmations; do not describe3blind independent replications.

Seed42 review metadata augmented with relative_visual_pass/all_future_steps/pairedV2hash, preserving original scope/remainingfailures; rawreview+contacts now copiedserver. Both root42 and17 review hashes validated by gate. Keep finalseed42 and conservativeanalytic policy predeclared; do not choose bestseed.

Own /tmp/dgw-seedgate-tests removed local; server directory cleanup may remain. Model numerical code unchanged; only new aggregation/report/test files. No need rerun existing72tests until new functionalchanges. Current model/budgets locked.

## Completed seed17 pair (superseded by current seed303 below)

Exec **74239** ended normally, both seed17 models complete6000steps:

    CUDA_VISIBLE_DEVICES=5 ... python -u scripts/run_phase2_study.py --output runs/phase2_hybrid_s17_20261203 --seed 17 --projection-samples 3 --normalize-visibility --hybrid-fill --stages projective v2

Console runs/phase2_hybrid_s17_20261203.console.log; status runs/phase2_hybrid_s17_20261203/status.json. Latest~step400/6000 HYBRID, val .2234. V2 has NOT started. Hybrid flag/rasterizer options apply ONLY to projective stage; v2 uses exact prior spatialV2 recipe. Config preflight rejects seed/data/options mismatch even for completed stages. Root file lock prevents duplicate same-study launch.

Same quality dataset, h256/z64, hist4/horizon8, batch16, lr.0003, FP32,6000step budget perstage, val200,patience8,min_delta.0005,max_seconds1800 cumulative. STOP in active stage saves checkpoint; root STOP prevents later same-root stages. Before seed303/newroot verify prior root complete and no STOP/pause, quota available, GPU5 available. Do not queue another root blindly after STOP.

Seed17 archive/review complete; seed303 is ACTIVE as above. Do not restart seed17 or launch duplicate303.

## Fixed confirmation/selection protocol

configs/phase2_hybrid_protocol.json was updated BEFORE seed17/303 outcomes: require each paired seed improves mean-priorPSNR and BOTH-logRGBL1 versus pairedV2, max(residual/fallback flowfold)<=.002, and no major new relative visual tearing. Report all seeds/descriptive variation, no window-IID significance. Hybrid vsV2 capacities/loss components differ; report counts, not a pure parameter-matched architecture claim. Hybrid ablations fix capacity.

Final candidate seed **42** fixed inadvance; never choose bestseed from confirmation. Conservative **ANALYTIC ego policy** predeclared (single-seed residual gain only.00065m). Freeze with scripts/freeze_prediction_checkpoint.py and parenthash/reason after confirmation. No new-date tuning or resuming training because of independent result.

## Completed hybrid main and matched ablations — archived

Root runs/phase2_hybrid_20261203, exec81651(main) and17312(ablations) ended0. All3 completed6000steps; best main6000. Complete checkpoints/logs/reports/GIFs copied local/server. Public docs/experiments/phase2_hybrid/, report docs/PHASE2_RESULTS.md, README linked.

Full416old-val **mean-prior** results:

|Variant|PSNR|RGBL1|gradientL1|residualfold|fallbackfold|
|---|---:|---:|---:|---:|---:|
|Full hybrid|18.10574756|.08187426|.06366656|0|0|
|No geometry|16.99473034|.09713513|.07111208|0|.00223101|
|No future motion|17.91722451|.08406334|.06478595|0|0|

All757612params. Full-vs-cleanV2seed42 gain.9503dB; no-geometry gap1.1110dB, no-future gap.1885dB. Single-seed combined-module evidence, NOT isolated DGGT information causality. Geometry removal also removes physical prior and makes geometry auxiliary loss harder; jointval losses not cross-model ranks. No-future keeps historical motion/speed. Its ego scores require future-label-matched baselines; do not compare directly to logged-future analytic baseline as a learned improvement.

Main checkpoint491403f6b19fc337648e6565aa80dae6d87673ad1e06eb29c3bc90990b61293d
No-geometryc2a7017fd91c5fb8d2bd46e6d444534710f740c713392b6153926b6e406d4314
No-futuref55309346d371ab36e5654e6d53c423e8610ec85f19b4cf73136e82dc62412f9

No-geometry fold.2231% exceeds candidate.2% criterion; this is an ablation failure, NOT a reason to change full-model threshold. No-geometry effective render support1 means identity anchor support, NOT physical depth coverage; geometrytrust0. Full geometrytrust.6184/support.9445.

### Careful visual decision

PROVISIONAL_RELATIVE_PASS_FOR_REPLICATION_NOT_FINAL_ADOPTION. All8steps of middle window of BOTH val logs compared with V2 and older projective fill: less V2 localfolding and fewer earlier hole/stripe artifacts, meeting original RELATIVE criterion (no obvious additional foreground tearing). Foreground blur, wrongwhitebuilding/signagecontent, disocclusion/laneerrors remain obvious; DO NOT call high-fidelity/resolved. reviewdecision in run visual_review/decision.json and public visual_review.json; contact sheets show ALL steps. It qualifies replication, not an absolute quality pass. Final adoption still depends on paired confirmations.

scripts/compare_prediction_visuals.py reproducibly builds sheets after scene/anchor/window/mode checks, records sourceGIF hashes. Original legacyV2 metadata lacked checkpoint hash; old GIFs preserved. AFTER ablations exited, regenerated **visualizations_verified** from sameV2checkpoint with current script on GPU5, before precision smoke/seed17; downloaded local. Public comparison_inputs.json now binds checkpoint hashes for ALL models, using verifiedV2. No metric retuning.

## Hybrid implementation and verification

models/projective.py: observed64slot4x16 DGGT rays fit normalized intrinsics, interpolate inverse depth, static cumulative conditional SE2 forward splat, z-buffer.5m. Not dense Gaussian rendering/dynamicactor reconstruction; camera/vehicle alignment approximate. RGB never renders predicted Gaussian head.

43inputchannels: RGB6+latent/motion16+geometry17+render3+support1. Full32/down48/64/refine96→48→8. Hybrid adds anchor sampling±24/8pixels and learned geometrytrust to supported projective residual sampling±4/2pixels. Color repair±.1. Missing physical support uses historical texture; cannot generate true unseen semantics. Both fields' regularizers averaged with original.05weight; both fold metrics must pass. hybrid_fillFalse preserves older5channel head/checkpoints. projection_samples3 and normalize_visibilityTrue train+infer consistently; defaults1/False preserve old bilinear splat/double-attenuation behavior for strict reproducibility.

68local/server tests passed. Per-stage torch.cuda.reset_peak_memory_stats added BEFORE seed17 so V2 does not inherit hybrid peak; older ablations imported previous train.py, so their memory maxima may retain same-process earlier peak. Numerical training unchanged. Full hybrid actual-cache single-batch FP16/BF16 forward/backward passed AFTER ablations exited and BEFORE seed17; gradients finite, NO optimizer updates, not full mixed-precision training convergence. Result runs/phase2_hybrid_20261203/precision_smoke.json and publicsummary. CUDA torch kept.

Own /tmp/dgw-hybrid-tests and /tmp/dgw-confirmation-tests removed local/server; /tmp/dgw_validation_contact.py removed, repository-native sheetbuilder replaces it. Temp precision builders /tmp/dgw_precision_smoke.py and /tmp/dgw_hybrid_precision_smoke.py still exist local/server; clean after final archive. Preserve ALL experimental records/checkpoints including failed/partial trials.

## Earlier completed diagnostic study — not final selected model

runs/phase2_projective_area3_20261203: full17.84953dB/.08401878L1; no_geometry17.00367/.09760099; no_future17.71012/.08581097. All6000,seed42,756313params. Full numericalpass but visualFAIL(striping/speckle/holes). Public docs/experiments/phase2_projective/, allweights local/server. Checkpointff1b924a8ae7573cbc6eff3617e834e98cb45dd28269974ada763263509c29ae. Do NOT pass --visual-reviewed for THAT study. Its selection_numeric_only.json retains V2/analytic.

Earlier train1/eval3 diagnostic area3.pt in runs/phase2_projective_20261202/projective, parenthash recorded; PSNR17.8370 versus17.7682 original, still visualFAIL. No newtraining; not a consistent train3 comparison. Old study-root STOP files remain. Do not resume obsolete partial ablations in old phase2_study or sharp_study.

## Established data and baseline evidence

Original cache: data/processed/kitti_driving_dggt_full,20logs7915frames,stride1, causal DGGT width280/context4/BF16.
Hash530ace9e649006e9679d5fe6a64b7aaf4e06fc72efc190e5baa992c791472bc5.
Train16logs6657frames6481windows; val2logs438frames416windows; known test2logs820frames798windows. Val0013/0056; known test0059/0009. All validation windows speed>10m/s, none mean|yaw|>.1rad/s. Empty strata cannot support low-speed/strong-turn claims.

Train-only audit scripts/audit_motion_quality.py: exclude entire trainlog if>5% transitions have positional-vs-recorded velocity mismatch>5m/s. Only0093 fails (50.46%; sampled pos_accuracy44m). Hardlinked immutable quality view data/processed/kitti_driving_dggt_quality_v1,15trainlogs6224frames6059windows; val/test unchanged. Hash07b7cba73137db70902528e091e2327bbbc3f59827543e275f1bc5697de99a52. Scene exposure changes too; do not claim isolated label-causality proof.

CleanV2 seed42: runs/phase2_clean_v2_s42,6000steps,best6000. Val meanPSNR17.1554,L1.094638,gradient.070946,fold.0003605. Seeded egoADE.06631m vs originalV2.09960 and analytic.06776. One seed only: no robust learned-ego superiority. Prefer analytic unless confirmation evidence supports residuals.

Sparse LiDAR diagnostic runs/phase2_dggt_lidar_diagnostic.json:21687patches,stride16,weighted depthMAE2.36083m. Per-episode date bug fixed; patch medians mix occlusion layers, not dense depth/occupancy evaluation.

Rejected prototypes, evidence retained:
- runs/phase2_study_20261202/multiscale:6000steps,PSNR17.6888,blur/gradientenergy~60%GT,appearancegate.5279;warp-only15.2921. Its no_geometry incomplete~600steps, STOP-paused.
- runs/phase2_sharp_study_20261202/multiscale:6000steps,PSNR17.2327,failed+.3dB threshold and vehicle deformation. Its no_geometry incomplete~1400steps, STOP-paused.
- runs/phase2_projective_20261202/projective:train1,6000steps,PSNR17.7682,L1.085269,holes/stripes;checkpointf343a77d35c15f39aca402ba1b05cfc0ff811d49f06ba9adda80d736e63ef088.
Do not count partial obsolete stages as completed ablations. Keep all checkpoints/logs.

## Independent data — cached, STILL UNSCORED

New KITTI2011_09_30_drive_0016_sync:279frames,28.94s,mean14.02m/s,test-only.
Raw data/kitti_independent/raw; stereo data/processed/kitti_independent_stereo; cache data/processed/kitti_independent_dggt.
Cache279/279,zero fully-invalidframes,validfraction.9984319.
Cachehash c97abacc3ab19a0382448857e384a953faa51ea391913208ed4fc5ec521148cc
Frontendhash352652738a5480b8d3ee9dd521ce07b528e5a297bd3feca4d07427dac6d87def,width280/context4/BF16 matches old.
Manifest runs/independent_cache_manifest.json. Raw retained .9887GB; original28.02GB; total<50GB. ZIP deleted after CRC/SHA verification. No download pending. Local7890→server17892 proxy authorized if needed; DGW_HTTP_PROXY explicit. Temporary download tails/headers removed.

Freeze architecture/ego policy on OLD validation only before scoring new data ONCE. Different KITTI date is log/date holdout, NOT cross-dataset generalization or proof unseen by pretrained frontend. evaluate/visualize --external enforce evaluation-only test split, disjoint logIDs, same frontend protocol, training/evaluation hashes. Training rejects evaluation-only datasets. Old test logs already seen: known-log diagnostics only.

## Remaining required work

1. Finish ACTIVEseed303 pair, archive/evaluate/visualreview; run validated confirmation gate over42/17/303. No further architectural changes or extra seeds before the planned independent evaluation. Check process/quota.
2. If confirmed, explicit seed42/analytic freeze and ONE new-date evaluation/fixed-rule GIF; do not tune after seeing it. If not confirmed, report failed criterion and conservative fallback, do not dilute threshold or fabricate success.
3. Final public summaries/curves/GIFs and candid limitations; update README/defaultrecipe/docs/RSSM.md/World_Model.docx, DGGTfrontenddoc data/caching facts as needed. Current Wordworlddoc4pages is pre-hybrid; MUST update final architecture/results. Only2coreDOCX. Documents skill read/announced; bundledpython /home/vb/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3; /tmp/render_world_doc.py plus prior bundled-LO compatibility wrapper work. Render+inspect EVERY finalpage, retainnativeOMML/styles. Cite each editedDOCX finaloutput exactlyonce.
4. Final meaningful tests, provenance/checkpoint hashes, small actualFP16/BF16 training-path smoke if claiming training support (existing checks onlymanualsinglebatch withscaler256, not full default training); no CPU-only packages. No concurrentGPUtasks. Clean own temp fixtures/scripts, preserve all experiment/checkpoints.
5. Commit/push/server-sync preserving stagedextras; pause rssm ONLY when sufficient reproducible outcome actually achieved. Report short-horizon32x96, foreground/disocclusion, narrowlogs, pseudo-geometry, no fullDreamer/closed-loop/cross-dataset limitations.

## Git / server state

Local master→originmain, githubQuan2630345594/DriveGaussianWorld. Currentbeforethisheartbeat local/serverHEADa70638a pushed. Later documentation/artifact commit may exist, inspect actualHEAD/status. Local numericcode stable; no uncommitted model changes expected.
Server pre-existing staged **D LICENSE and A output/.gitkeep MUST remain uncommitted and untouched**. Never blanket gitadd. Sync own explicit paths via gitbundle+tar, stage those paths only, fetchbundle and reset--softFETCH_HEAD, verify only2extras remain.
Push working:

    git -c 'core.sshCommand=ssh -o ConnectTimeout=10 -o ProxyCommand="nc -X connect -x 127.0.0.1:7890 %h %p"' push origin HEAD:main

rm-f previously tool-reviewrejected; explicitpathlib.unlink/shutil.rmtree on identified own temporary paths worked. No unresolved approval request.
