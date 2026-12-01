# Functional prediction repair — completed

Completed 2026-12-01 under the user's authorization to modify architecture and run validation-driven experiments. The declared first-stage short-horizon engineering checks pass. This is not completion of the user's broader paper goal: foreground/disocclusion quality, ego accuracy, stochastic diversity and independent cross-dataset evaluation remain unresolved.

## Selected result

Default is spatial RSSM V2: h256/z64, history4/horizon8, batch16, seed42, FP32, 6000 updates, direct prior+posterior reconstruction, RGB MSE2, KL.01, flow regularization.05. Both new runs used only physical GPU2, one GPU experiment at a time. Best V2 step6000; checkpoint hash8a0d9b47f64ee75200bc3312410c0130cf75d6e60fd1392da2cccf1595781ccf. Training elapsed716.9s, peak allocator772.7MiB. Full DGGT cache remains complete (20logs,7915frames).

All416validation windows: prior mean PSNR17.1827 vs persistence14.2900dB, RGB L1.09483 vs.12601. Both validation logs improve. V1 had comparable PSNR but5.21% local flow folds; V2 lowers this to0.10%. Fixed middle-window GIFs were reviewed at first/middle/final frames; background motion is learned, but foreground vehicles still blur/stretch near0.8s. Latent-decoder-feature zeroing yields15.0154dB; it is an OOD dependency diagnostic, not a retrained ablation. Action perturbations lack counterfactual truth.

V2 validation egoADE.0996m remains worse than analytic.0678m. Following validation-only selection, a single known-test diagnostic gives PSNR18.9586 vs15.7805dB and egoADE.3219 vs.0538m. Test logs were previously observed; these results cannot be labeled a new blind test and were not used for configuration changes.

## Preserved work

Report: docs/SPATIAL_RESULTS.md. Public records: docs/experiments/rssm_spatial_v1_20261201 and rssm_spatial_v2_20261201. Full logs, best/last weights and recovery state remain under runs/ on both local and server. Updated README, RSSM.md and World_Model.docx reflect actual architecture and limitations. Local and server51tests pass, FP16/BF16 loss/backward finite, legacy strict-load compatible. Temporary test fixtures are cleaned; CUDA PyTorch retained.

Server: ssh114.214.215.13, /home/tiger/Disk/DriveGaussianWorld, Python /home/tiger/ProgramFiles/miniconda3/envs/parkings/bin/python, PYTHONNOUSERSITE=1. Reproduction: CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. python scripts/run_spatial.py. Completed outputs are reused for diagnostics; do not start duplicate training. Preserve pre-existing server staged D LICENSE and A output/.gitkeep.

The quota-recovery heartbeat is paused after final publication because the authorized first-stage repair is complete. Further research experiments require a new task or user steering; do not extend training automatically.
