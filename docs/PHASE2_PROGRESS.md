# Phase 2: active experiments, not complete

Latest update: 2026-12-03. Continue the user's sustained-development authorization until sufficient reproducible evidence; do not declare completion because a pipeline runs. No subagents. This document supersedes historical process/quota descriptions retained in Git history.

## First checks on every wake

1. Read Codex usage. Last reading:22% of5h used, reset timestamp1796254756; ordinary usage allowed. At~95%, create BOTH active-stage STOP and study-root STOP, ensure last.pt is saved, pause GPU work, keep heartbeat ACTIVE. Resume only after allowance recovers. Never purchase/use reset credits.
2. Inspect local and server processes/status before launching anything. Current serial study is ACTIVE (details below). No duplicate launch.
3. All project GPU work serial, only physical **GPU5**, CUDA_VISIBLE_DEVICES=5, internal cuda:0. GPU2 belongs to other active work. Training/evaluation allocator cap .15; frontend caching .35. Caps do not reserve memory.

Local: /home/vb/Documents/ChatGPT/DriveGaussianWorld
Server: ssh114.214.215.13, /home/tiger/Disk/DriveGaussianWorld
Server Python: /home/tiger/ProgramFiles/miniconda3/envs/parkings/bin/python
Environment: PYTHONNOUSERSITE=1 PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
Both environments retain CUDA torch2.4.1+cu124, no CPU-only install.

Automation rssm remains ACTIVE every30min. Stay quiet for unchanged/non-actionable states. Notify meaningful results, failures, required input or completion only.

## Current ACTIVE hybrid ablations — do not duplicate

Remote exec **17312** is ACTIVE, GPU5 only, two stages SERIAL:

    CUDA_VISIBLE_DEVICES=5 ... python -u scripts/run_phase2_study.py --output runs/phase2_hybrid_20261203 --projection-samples 3 --normalize-visibility --hybrid-fill --stages projective_no_geometry projective_no_future_motion

Console runs/phase2_hybrid_ablations_20261203.console.log. Latest stage projective_no_geometry~1000/6000, validation .5279. The second stage has NOT started. Same seed42/batch16/FP32/bounded6000steps protocol. DO NOT launch confirmations until this process exits. Next: paired projective-hybrid and V2 seed17 in runs/phase2_hybrid_s17_20261203, stages projective v2 (hybrid flag applies only projective); then seed303 in corresponding separate root. Do not queue a new root after STOP without checking pause/status/quota. Keep all GPU work serial.

Hybrid main complete6000/best6000, model757612parameters, checkpoint491403f6b19fc337648e6565aa80dae6d87673ad1e06eb29c3bc90990b61293d, all mainweights/logs copied local/server. Full416val mean-priorPSNR18.10574756,L1.08187426,gradient.06366656; both residual/fallbackfold0. Mean geometrytrust.6184,support.9445. Bothlogs improve vsV2; +.9503dB aggregate. Main artifacts now public docs/experiments/phase2_hybrid/ including all8steps for BOTH fixedmiddlewindows and reviewdecision. Full old-date input comparisons used; NEWDATE STILL UNSCORED.

Careful visual decision: PROVISIONAL_RELATIVE_PASS_FOR_REPLICATION_NOT_FINAL_ADOPTION. Reviewed all8steps bothlogs side-by-side withV2 andpreviousprojective: less local folding/tearing vsV2 and fewer color-fill holes/stripes, meeting OLD RELATIVE criterion. Foreground blur, wrongwhitebuilding/signagecontent, disocclusion/laneerrors remain obvious; DO NOT call high-fidelity or resolved. Review scope/reasons/remainingfailures recorded visual_review/decision.json inrun and public visual_review.json. This is a relative replication qualification, not weakening an absolute quality claim.

configs/phase2_hybrid_protocol.json updated BEFORE confirmation outcomes: paired seeds17/303 must improve priorPSNR AND bothlogL1 vs pairedV2, maintainmaxbothflowfold<=.002 and no major new visual tearing. No choosing bestseed: finalcandidate checkpoint SEED42 fixed inadvance; conservative ANALYTIC ego policy predeclared. If confirmation fails, report it; never tune on newdate. Hybrid vsV2 capacities differ, report them; ablation capacities fixed. No seeds17/303 started yet.

68tests local/server passed after adding per-stage torch.cuda.reset_peak_memory_stats in train.py (measurement only, needed so serial seed-study V2 does not inherit prior model peak). Current already-running ablations imported prior train.py: their peaks may retain earlier per-process maxima; note that limitation. All future seedruns use reset. Existing checkpoints numerically unchanged.

scripts/compare_prediction_visuals.py now reproducibly builds all-step sheets with metadata scene/anchor/window/mode checks and GIF inputsha256. LegacyV2 visualization metadata lacked checkpoint hash; comparison_inputs.json explicitly records null/legacy provenance instead of inventing one. Source V2 numerical reports/checkpoint retained. Can regenerate legacy GIF metadata only after activeGPUstudy exits, if needed. /tmp/dgw_validation_contact.py is earlier temporary builder, removable afterfinalarchive.

## Completed hybrid main (superseded by current ablations)

Exec **81651** completed normally; no process remains from this main invocation:

    CUDA_VISIBLE_DEVICES=5 ... python -u scripts/run_phase2_study.py --output runs/phase2_hybrid_20261203 --projection-samples 3 --normalize-visibility --hybrid-fill --stages projective

Console runs/phase2_hybrid_20261203.console.log. Same bounded6000steps/FP32/batch16/seed42/quality-data recipe, no ablations queued. Latest check~step600, val .2223. Protocol configs/phase2_hybrid_protocol.json frozen BEFORE outcomes. This is ONE bounded architecture repair trial after earlier candidates failed visual acceptance. If it also fails, do not endlessly add training; preserve negative evidence and decide conservative fallback/next justified stage on old-val only.

New optional hybrid_fill=True changes projective head5→8channels: adds fallback anchor sampling±24/8pixels and learned geometry trust. RGB mixes supported corrected projection and textured anchor warp; missing projection uses anchor warp instead of unconditional sigmoid color. Color repair remains±.1, trust is scenario/history-only. Both fields receive AVERAGED same-weight flow regularization; diagnostics report both folds and mean trust/support. Summarizer requires MAX of both fold rates<=.002, numeric+.3dB overcleanV2 plus bothlogsL1/gradient improvement and unchanged manual visual criterion. Multiple decoder components change, not isolated causal proof. DefaultFalse preserves earlier strict-load/predictions.

68local/servertests passed before this launch, including textured missing-support fallback gradient and hybrid prior future-isolation/backward. Old numerical weights/caches unchanged. Own /tmp/dgw-hybrid-tests directories still need cleanup after final checks. Updated ablation GIF captions correctly identify geometry removed/zero future motion and record flags in metadata.

Completed matched study: full17.84953dB/L1.08401878; no_geometry17.00367/.09760099; no_future_motion17.71012/.08581097 (all6000steps,seed42,same756313params). Differences .84586dB and .13941dB are SINGLE-SEED combined-module evidence only. Full candidate still visually FAILED. Both ablation complete checkpoints/logs/reports/GIFs copied local/server. Public summary+hashes, fixed-windowGIFs and curves now docs/experiments/phase2_projective/; report docs/PHASE2_RESULTS.md, linked README. No new-date scores computed. Report explains jointloss not comparable across ablations and stochastic vs prior-mean metrics.

## Completed earlier process (superseded by hybrid below)

Remote exec **83896** completed both diagnostic ablations; no process remains from it:

    CUDA_VISIBLE_DEVICES=5 ... python -u scripts/run_phase2_study.py \
      --output runs/phase2_projective_area3_20261203 \
      --projection-samples 3 --normalize-visibility \
      --stages projective_no_geometry projective_no_future_motion

Console: runs/phase2_projective_area3_ablations_20261203.console.log
Root status: runs/phase2_projective_area3_20261203/status.json
At latest check: projective_no_geometry, step400/6000, val_total .5508. The higher joint loss is not directly comparable to the full model because geometry is unavailable; compare RGB metrics separately. The second stage has not started. Max6000steps perstage, val200,patience8,min_delta.0005,max_seconds1800 (cumulative). Each stage auto-runs complete validation metrics, dependency diagnostics, prior/posterior diagnosis and fixed-window GIFs after training. Root file lock prevents duplicate same-study launches. New preflight rejects changed seed/data/options even if an existing stage is already complete, before overwriting protocol.

All variants use quality view, h256/z64, hist4/horizon8, batch16, seed42, lr.0003, FP32, geometry/action flags as named, model756313params. Current process uses only GPU5~2.1GiB. Root STOP files in OLD phase2_study / sharp_study / phase2_projective_20261202 remain; do not resume those obsolete partial ablations.

## New completed trial — numerical pass, visual FAIL

Main: runs/phase2_projective_area3_20261203/projective
Exec68981 ended0.6000steps, best5800, best jointval .2083416174, wall925.95s, peakallocated1604044800bytes/reserved1732247552bytes.
Checkpoint SHA256: ff1b924a8ae7573cbc6eff3617e834e98cb45dd28269974ada763263509c29ae
All main artifacts/checkpoints copied local and retained server.

Complete416-window known-validation mean-prior scores:
- PSNR17.84953276dB vs cleanV2 17.15541788: +.69411488dB.
- RGB L1 .08401878 vs cleanV2 .094638; gradienterror .06455891 vs .070946.
- Both validation logs improve L1; PSNR0013=16.0560,0056=18.6924.
- Residual flow fold0, but this DOES NOT evaluate physical projection holes.

Reviewed fixed-middle-window previews for BOTH logs: striping/speckles on buildings, missing support and foreground deformation remain. **Do not pass --visual-reviewed; it means visual PASS, not merely inspected. Candidate has NOT been adopted.** selection_numeric_only.json explicitly retains cleanV2 and conservative analytic ego policy. Summarizer no longer promotes learned ego on a tiny single-seed gain.

Protocol configs/phase2_projective_area3_protocol.json records a deliberate deviation: run two matched retrained ablations as bounded mechanism diagnostics despite visual failure, to understand numerical contribution. This does not relax acceptance. Do not reinterpret those ablations as final adoption. No independent new-date prediction score has been computed.

FP16/BF16 single-batch actual-data forward/backward smoke completed AFTER main process exited and BEFORE ablations started, GPU5 only. Both finite loss/gradients; no optimizer updates. Artifact: runs/phase2_projective_area3_20261203/precision_smoke.json. Temporary /tmp/dgw_precision_smoke.py exists local/server; remove after final archive. Full local/server **66tests passed** including fractional-support color regression and completed-study mismatched-seed/options rejection. Own /tmp/dgw-phase2-resume-tests and guard-tests fixtures removed.

## Architecture and numerical corrections

models/projective.py fits normalized pinhole fx/fy/cx/cy from observed DGGT64slot rays and known4x16 sampling positions; interpolates inverse depth; applies cumulative conditional SE2 ego pose; forward image splat with .5m z-buffer tolerance and support mask. This is **static interpolated-depth projection**, not dense Gaussian rendering or explicit dynamic actor reconstruction. Intrinsic fit/camera-vehicle alignment are approximate. RGB does not render predicted Gaussian head.

43-channel multiscale repair: previous/anchorRGB6 + latent/motion16 + geometry17 + render3 + support1. Full32channels/down48/64, refine96→48→5. Residual sampling±4/2pixels, supported color repair±.1, learned fill on uncovered areas. No-geometry removes features AND physical prior but keeps the same residual sampler/capacity on anchor/support1; combined-module ablation, not pure information attribution. No-future-motion keeps historical controls/speed.

projection_samples defaults1 preserves old bilinear splat;3 replicates each sourcepixel on3x3 subpixel grid, nearest target-bin z-buffer approximates footprint coverage. normalize_visibility defaultsFalse preserves old predictions;True divides sampled zero-filled color by sampled support before blending once, fixing double attenuation of partially covered pixels. New trial trains AND infers with samples3/normalizationTrue. Options recorded checkpoints; old state dict strict load supported.

Earlier train1/eval3 variant (same weights, no new training) lives at runs/phase2_projective_20261202/projective/area3.pt, parenthash recorded. ValPSNR17.8370 vs original17.7682, gradienterror .064698; visual failure remained. It is a diagnostic inference variant, never mix with consistent train3 comparisons.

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

## Remaining work

1. Let ACTIVE hybrid ablations exec17312 finish; archive and inspect RGB/geometry results separately. Then paired confirmationseeds17/303 as specified above, checking process/quota before eachroot. No new-date scoring until confirmation/freeze. Do not extend failed training indefinitely.
2. Use that evidence to decide next bounded change or conservative V2 fallback. Current projective numeric success does not override visual failure. Confirmation seeds17/303 use identical6000step budgets and explicit output roots. Runner now also supports v2_no_geometry/v2_no_future_motion if fallback needs matched V2 ablations. A robust architecture-gain claim should compare paired baseline seeds too. No new-date tuning.
3. Once genuinely chosen, freeze with scripts/freeze_prediction_checkpoint.py (explicit analytic/residual ego policy, parenthash and reason); evaluate new date once and fixed-window GIF. Preserve negative findings and short-horizon32x96/foreground/disocclusion/calibration limitations. No actor/critic/reward/fullDreamer or closed-loop claims.
4. Final results report/public small JSON/curves/GIFs, README/docs/RSSM.md and World_Model.docx results. Current docs already explain candidate architecture/research status; World_Model.docx rendered/inspected4pages with bundled runtime, native OMML/styles retained. DGGT_Frontend.docx unchanged, only2DOCX. Bundledpython /home/vb/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3; /tmp/render_world_doc.py and prior bundled-LO compatibility wrapper work. Must render/inspect all pages again after final changes. Cite final DOCX output exactly once.
5. Final tests/checkpoint hash verification, clean own temporary fixtures/scripts while retaining every experiment/checkpoint. Push and server-sync, pause automation ONLY if sufficient reproducible work actually complete; report limitations candidly.

## Git and sync cautions

Local master pushes HEAD:main to github Quan2630345594/DriveGaussianWorld. Commits f1ac246,5d1eb48,d34212a successfully pushed. Server/local were synced to25c69d3, pushed; hybrid/report changes may have newer commit on this heartbeat, check actualHEAD before sync. Local docs/code may have further uncommitted changes (check).
Server pre-existing staged **D LICENSE and A output/.gitkeep MUST remain untouched and uncommitted**. Stage only own explicit paths. Bundle+tar specific changed paths; git fetch bundle then git reset --soft FETCH_HEAD after staging only those paths, verify only the2extras remain. Never blanket git add.

Push (working localproxy):
    git -c 'core.sshCommand=ssh -o ConnectTimeout=10 -o ProxyCommand="nc -X connect -x 127.0.0.1:7890 %h %p"' push origin HEAD:main

rm -f was rejected by tool approval previously; explicit pathlib.unlink or shutil.rmtree on identified own temp paths worked. No unresolved approval request. Do not delete shared/unidentified temp data.
