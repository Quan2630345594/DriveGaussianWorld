# RESUMED 2026-12-03 — bounded consistent rasterization trial

Quota reset confirmed (2% used); no duplicate project processes, GPU5 idle. Code HEAD5d1eb48 successfully pushed to main and server synced; server only staged extras remain. Local documentation may have newer changes. Old summaries below are historical.

Reviewed train1/eval3 validation: PSNR17.8370, L1.084725, mean-prior gradienterror.064698, both logs better than cleanV2. Fixed previews still have holes and foreground distortions: not accepted. Identified additional premultiplied-color bug: sampling zero-filled render then multiplying sampled visibility attenuated boundaries twice. New opt-in normalize_visibility recovers visible color before blending; defaults preserve existing checkpoint predictions. A constant-color fractional-support regression test checks it. Full local/server65tests passed. README and RSSM.md now describe research candidate status, not final adoption. World_Model.docx expanded to4pages with native equations/styles preserved; all4pages rendered with bundled LibreOffice and inspected, no clipping. DGGT_Frontend.docx unchanged; still onlytwo technical DOCX. Summarizer now supports --candidate projective; --visual-reviewed must mean visual PASS, not simply viewed.

Preregistered configs/phase2_projective_area3_protocol.json: new output runs/phase2_projective_area3_20261203, same bounded6000-step budget, seed42, samples3 and normalize_visibility true in BOTH train/eval. Main stage only first; inspect old-val artifacts before matched ablations. Remote exec68981 is ACTIVE, console runs/phase2_projective_area3_20261203.console.log, at step2000/6000 (bestval .2158 at1800), peak1.604GB allocator / process~2.1GiB. Command: CUDA_VISIBLE_DEVICES=5 PYTHONNOUSERSITE=1 PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /home/tiger/ProgramFiles/miniconda3/envs/parkings/bin/python -u scripts/run_phase2_study.py --output runs/phase2_projective_area3_20261203 --projection-samples 3 --normalize-visibility --stages projective. Do NOT launch another GPU job while it runs. Bounded6000steps and validation plateau stop remain enabled. No independent log scores. All project GPU work serial on GPU5. Root old-study STOP retained; do not resume obsolete partial ablations. Preserve server staged D LICENSE/A output/.gitkeep.

# Historical quota-pause record — superseded by RESUMED section

Latest update: usage97%, resets2026-12-03 02:16 CST. User explicitly requested pause at5h allowance and automatic continuation after reset. Heartbeat rssm stays ACTIVE. On wake, read usage first; if still exhausted, do not launch GPU work. No reset credits. After quota recovery, continue the pending research below. There are currently NO project GPU jobs running.

Projective main completed6000steps, best validation loss.2094684, elapsed950.9s,756313parameters,peak1.576GB allocated. Checkpoint f343a77d35c15f39aca402ba1b05cfc0ff811d49f06ba9adda80d736e63ef088. PriorPSNR17.76817,L1.085269,gradient.066248; bothlogs improve versuscleanV2, but fixedpreview has projection holes/stripes. No final adoption yet. Fullrun locally downloaded runs/phase2_projective_20261202/projective. Source training process ended0; remoteexec55196closed.

Latest rasterization correction (UNCOMMITTED when written): projection_samples option default1 preservesoriginal bilinearsplat. For samples3, sourcepixels are replicated on3x3subpixelgrid, then projected into nearest target bins with z-buffer; approximates projected pixel footprints and reduces magnification holes. Same weights, no new training. Added tests: identity projection for1/3samples, total5projective tests passed; global suite last63passed before extra parameter case (expected64, mustrun). New optional RSSM projection_samples recordedcheckpointconfig.

A validation-only derived checkpoint area3.pt was created from best.pt using /tmp/dgw_area_variant.py onserver; it records parent hash and projection_samples3. Exec59619 completed0, GPUfree. Reports area3_validation_metrics.json / area3_validation_diagnosis.json and area3_visualizations/ are READY but NOT YET INSPECTED due quota. Log runs/phase2_projective_area3_validation.log. First action afterreset: inspectthesevalidationmetrics/GIFs, compare tooldprojective/base V2, decide usingOLDval only. No independent prediction score has been computed. Do not mistake ready artifacts for acceptance.

If area3 fixesvisuals, preregister consistent training/inference rasterization protocol for matched ablations and confirmationseeds; same-budget train1→eval3 is an inference-variant experiment, not retrained3samples. Alternatively retrainfull3samples before matchingothercases; beexplicit andbounded. If stillpoor, documentfailure anddecidevalidation-drivennextstep; don’t endlesslyextendtraining. Usergoal requires sufficient reproducible evidence, not perfection or SOTA claims.

Latest visualize_predictions.py reformatted and addsstaticDGGT baselinecolumn plus explicit--dataset/--external provenancechecks fornewtest; now5columns forprojective. It supportsnewauxiliaryprojective_prior_rgb. Coreimplementationcommitted/pushed/serverHEADf1df1e0; latestarea/visual/progress changes needcommit/push. Serverstagedextras remainDLICENSE/Aoutput/.gitkeep; preserve. Root runs/phase2_projective_20261202/STOP created forquota pause; remove onlyafterrecoveringquota. There is no active training tocheckpoint; allcompletedweights andlast.pt alreadyretained. Independentcache/rawcomplete, UNSCORED. Documents skill read but DOCX not yetedited; finaldocs/report/publicartifacts/tests/cleanupstillpending.

---

# Phase 2: active research and engineering

The user authorized sustained work on 2026-12-02 until there are sufficient reproducible results. Do not declare completion because a pipeline runs or quota is low. Scope: improve visual prediction, diagnose ego errors, measure geometry/action contributions, confirm across seeds, then evaluate untouched data and publish artifacts. No subagents.

## Safety and execution

Use **one physical GPU only: GPU 5**, internal cuda:0, with CUDA_VISIBLE_DEVICES=5. All project GPU jobs run serially. GPU 2 is occupied by other work. Training uses allocator fraction .15; the completed frontend cache used .35. These are caps, not reservations.

Local repository: /home/vb/Documents/ChatGPT/DriveGaussianWorld. Server: ssh 114.214.215.13, /home/tiger/Disk/DriveGaussianWorld. Server Python: /home/tiger/ProgramFiles/miniconda3/envs/parkings/bin/python. Set PYTHONNOUSERSITE=1, PYTHONPATH=., OMP_NUM_THREADS=2, OPENBLAS_NUM_THREADS=2. Local .venv and server both retain CUDA torch2.4.1+cu124.

Local and server HEAD f1df1e0, pushed to GitHub main. Earlier commits 7c7531c/d86b040 implement the controlled-study framework and sharp prototype. Local branch master pushes HEAD:main. Server has pre-existing staged D LICENSE and A output/.gitkeep: preserve, never commit them. The visualization script and this progress file have newer uncommitted edits.

## Historical process record (superseded)

Remote exec **55196** runs only the projective main model:

    CUDA_VISIBLE_DEVICES=5 ... python scripts/run_phase2_study.py --output runs/phase2_projective_20261202 --stages projective

Console: runs/phase2_projective_20261202.console.log. Current stage: projective, around step3200/6000, validation loss .2144. Config: quality dataset, h256/z64, history4/horizon8, batch16, seed42, FP32, lr.0003, val every200, patience8, min_delta.0005, max_seconds1800, memory_fraction.15. Options: decoder projective, gradient_weight.5, open_loop_weight1, RGB MSE2, KL.01, flow.05. Protocol: configs/phase2_projective_protocol.json. This invocation does NOT launch ablations automatically. Inspect status/process before launching any GPU work.

STOP in the active stage saves training state. Also create root STOP to prevent later stages. Remove only when authorized to resume with identical config. Heartbeat automation rssm is ACTIVE every30min and reads this file. Last quota reading was66% used; reset is 2026-12-03 02:16 CST. At about95%, safely pause the active GPU work and retain checkpoints, leave heartbeat active to resume after reset. Do not purchase/use reset credits. Pause the automation only after actual completion.

## Established evidence

- Source cache:20logs,7915frames; original hash530ace9e649006e9679d5fe6a64b7aaf4e06fc72efc190e5baa992c791472bc5. Prior report docs/SPATIAL_RESULTS.md.
- Training log0093 has gross OXTS motion inconsistency:50.46% transitions differ by>5m/s between positional speed and recorded speed; sampled position accuracy44m. scripts/audit_motion_quality.py excludes training logs if>5% transitions breach5m/s. Only0093 is excluded. Validation/test unchanged. Hardlinked view data/processed/kitti_driving_dggt_quality_v1, hash07b7cba73137db70902528e091e2327bbbc3f59827543e275f1bc5697de99a52. This changes scene exposure; it is not isolated proof of label causality.
- Clean V2 completed6000steps: runs/phase2_clean_v2_s42, locally downloaded. Val priorPSNR17.1554, L1.09464, fold.0003605. Seeded egoADE.06631m vs prior V2.09960m and analytic.06776m. One seed only; do not claim robust ego gain.
- Old validation coverage is narrow: all416windows speed>10m/s, no mean abs yaw>.1rad/s. Empty strata are reported. Input interventions are dependency checks, not retrained ablations.
- Sparse LiDAR diagnostic on original cache, stride16:21687patches, weighted depthMAE2.36083m. File runs/phase2_dggt_lidar_diagnostic.json local/server. Patch medians mix occlusion layers; no occupancy/dense-depth claim.
- Unbounded multiscale prototype (runs/phase2_study_20261202/multiscale):PSNR17.6888 but blur, gradient energy~60% of truth, appearance gate mean.5279. Warp-onlyPSNR15.2921. Rejected despite numeric improvement. Its no_geometry run was STOP-paused incomplete around600steps. Keep results; never count it as a completed ablation.
- Bounded sharp prototype (runs/phase2_sharp_study_20261202/multiscale):PSNR17.2327, L1.09106, gradient error.06679, fold.001555. Failed preregistered+.3dB criterion and still distorted vehicles. Rejected. Its no_geometry run paused incomplete around1400steps. Do not resume these obsolete studies.
- Local/server63tests pass. Documents skill current26.1201.11735 and writing guide have been read and announced. No DOCX edit delivered yet.

## Current architecture

models/projective.py fits normalized pinhole intrinsics from historical DGGT slot rays, interpolates inverse depth, applies cumulative given SE2 ego motion, and forward-splats pixels with a .5m z-buffer tolerance. Network refines with bounded ±4/2pixel sampling, RGB correction±.1 on supported pixels, and learned fill in unsupported regions. This is **static interpolated-depth projection**, not dense Gaussian rendering or dynamic actor reconstruction. Camera/vehicle alignment and fitted intrinsics are approximate. RGB still does not render the predicted Gaussian head.

No-geometry mode removes both DGGT features and projective prior, but keeps the same residual sampler active on the anchor image. Bounds remain4/2pixels: interpret this as a combined prior/feature ablation, not pure information attribution. Tests cover intrinsic fit/identity, static expansion, gradients, future isolation and active no-geometry warp.

Inference also returns corrected warp_rgb, render_support and pure projective_prior_rgb (static projection with persistence fill in holes). Flow-fold scores refer to the RESIDUAL grid, not the physical projection. Standard evaluation now includes the pure projective RGB baseline with analytic ego/Gaussian motion.

The active process imported code before pure-prior auxiliary outputs were added. Training numerics are unchanged, but after it exits, re-evaluate validation with current code and regenerate GIFs to include the static baseline. Latest visualize_predictions.py supports explicit --dataset/--external with provenance checks and5columns for projective models. New inference code/weights remain compatible.

## Independent data: ready, still unscored

New log2011_09_30_drive_0016_sync,279frames,28.94s, mean speed14.02m/s. Raw collection1.134GB ZIP, retained.9887GB; combined with28.02GB existing data remains<50GB. ZIP deleted after CRC/SHA extraction. Download used allowed local7890→server17892 proxy and resumable ranges. Temp tail/header files were removed.

Raw data/kitti_independent/raw; stereo data/processed/kitti_independent_stereo; DGGT data/processed/kitti_independent_dggt. Cache verified279/279, zero entirely invalid geometry frames, valid fraction.99843; hashc97abacc3ab19a0382448857e384a953faa51ea391913208ed4fc5ec521148cc. Report runs/independent_cache_manifest.json local/server. Same frontend checkpoint352652738a5480b8d3ee9dd521ce07b528e5a297bd3feca4d07427dac6d87def,width280,context4,BF16.

Do not score new data until architecture and ego policy are frozen using OLD validation. evaluate --external requires test-only metadata, no log overlap, matching frontend and separate training/evaluation hashes. A different KITTI date is a log/date holdout, not cross-dataset generalization. Old test logs are known diagnostics only.

## Required remaining work

1. Finish projective main run, current-code validation/diagnostics and fixed-window GIF review. Acceptance uses configs/phase2_protocol.json plus visual quality: ≥.3dB over cleanV2, both logs lowerRGBL1, lower image-gradient error, meaningful visual improvement. Residual-fold metric alone cannot accept a projective render.
2. If accepted, run matched projective_no_geometry and projective_no_future_motion (same runner, SAME output root, explicit --stages; preserve prior full stage). Historical controls remain observed in future-action ablation. If rejected, retain V2 and diagnose further rather than fabricate success.
3. Confirm selected model with seeds17/303, same6000step budget. Runner supports --seed and --stages v2 or projective, separate output roots. Compare raw ego with analytic; use conservative analytic fallback unless validation evidence supports residuals. Never tune on new independent log.
4. Freeze selected checkpoint using scripts/freeze_prediction_checkpoint.py (explicit ego policy and parent hash), then one independent evaluation and fixed-rule GIF; no subsequent model changes from those scores. Tiny single-GPU FP16/BF16 smoke after training jobs finish; final server tests.
5. Archive all completed/failed experiment evidence, preserve weights locally/server, clean ONLY temporary unit fixtures. Update README, docs/RSSM.md, docs/World_Model.docx, final report/curves/GIFs. Two core DOCX only; no extra DOCX. Bundled Python path /home/vb/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3. /tmp/render_world_doc.py plus bundled-LO compatibility wrapper previously worked; final render and inspect ALL pages.
6. Commit/push final artifacts, sync server via bundle preserving staged extras, verify hashes, pause heartbeat only if outcome truly complete. Final response candidly distinguish engineering results from unresolved foreground dynamics, uncertainty calibration, cross-dataset and closed-loop claims.
