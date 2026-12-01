# Full Cache RSSM Baseline

Completed 2026-12-01. This is the first full-cache baseline of the unchanged Dreamer-style continuous RSSM. It contains no actor, critic or online reinforcement learning. No hyperparameters were changed after inspecting the held-out test.

## Data and protocol

The causal DGGT cache contains 20 KITTI road-driving logs and 7,915 frames, stride 1, width 280, context up to 4. Whole-log splits contain 16 training logs (6,657 frames, 6,481 windows), 2 validation logs (438 frames, 416 windows), and 2 test logs (820 frames, 798 windows). Windows overlap. All logs share the same recording day and may have geographically adjacent routes; this is not a cross-dataset generalization result.

The model uses history 4, horizon 8, hidden 256, stochastic latent 64, batch 16, FP32, seed 42, AdamW learning rate 0.0003 and gradient clipping 1. Windows are sampled with replacement. Actual prediction horizon averages approximately 0.828 seconds. The future condition is motion-derived acceleration and yaw rate, not issued vehicle controls. Validation uses fixed-seed open-loop prior predictions, not posterior reconstruction. KL is included in training loss but excluded from validation reconstruction loss.

The predeclared limit was 20,000 updates or 18,000 cumulative seconds; validation every 200 updates, patience 10, min delta 0.0001. This run stopped for **validation_plateau** at step **7400**. The validation-selected checkpoint is step **5400**, with loss **0.250704** (initial loss 0.394040). Test evaluation is a single final pass using seed 42, with five stochastic samples for additional trajectory summaries. Model selection did not use test metrics.

## Held-out test

| Method | RGB L1 ↓ | PSNR dB ↑ | Gaussian distance m ↓ | Ego ADE m ↓ | Ego FDE m ↓ |
|---|---:|---:|---:|---:|---:|
| learned_logged_motion | 0.11525 | 15.781 | 1.874 | 0.228 | 0.416 |
| learned_current_motion | 0.11526 | 15.780 | 1.889 | 0.228 | 0.453 |
| persistence | 0.11524 | 15.781 | 1.972 | 0.054 | 0.082 |
| action_warp | 0.11524 | 15.781 | 2.563 | 0.054 | 0.082 |
| constant_speed | 0.11524 | 15.781 | 2.593 | 0.146 | 0.324 |

The learned model has a PSNR difference indistinguishable at three-decimal precision (approximately +0.000 dB) against last-frame persistence. Gaussian distance changes by -0.098 m (lower is better). These are single-seed, overlapping-window measurements without statistical significance claims. Learned and baseline geometric support may differ; always inspect mask support and independent LiDAR diagnostics before drawing geometric conclusions. The action-warp baseline is reported separately.

## Resource use and recovery

Exactly one physical GPU was visible: GPU 0, RTX 4090 with approximately 48GB VRAM. No parallel model training or DGGT inference was launched. Training elapsed time was **430.3 seconds**, with **1,054,495** parameters. PyTorch peak allocated memory was **152.3 MiB**, and peak reserved memory was **170.0 MiB**. These allocator statistics exclude CUDA context, driver and other users' processes; the configured allocator limit was 15% of one card.

`last.pt` includes optimizer, gradient scaler, CPU/CUDA RNG and window sampler RNG states. A regression test verifies that a gracefully paused and resumed run matches uninterrupted parameters exactly. A `STOP` file requests checkpointed exit after the current update. A file lock prevents duplicate phase processes. No rate-limit reset or additional credits are purchased by the monitor.

## Artifacts and limitations

The [public experiment record](experiments/rssm_phase1_20261201/) contains configuration, data protocol, training summary, metrics, test report, learning curve, GPU identity and two fixed prediction GIFs. Best and last model weights remain on the server under `runs/rssm_phase1_20261201`. GIFs use the first valid window of each held-out log; no visually favorable selection was performed. The display is slowed for inspection, rather than real-time playback.

The RGB decoder outputs 32×96 frames by adding bounded pixel residuals; it is independent of the Gaussian head and does not render a dense 3D scene. Geometry metrics use DGGT pseudo-labels, not independent true 3D geometry. Ego displacement is partly determined by the supplied future condition, so trajectory errors cannot establish autonomous forecasting ability. These results establish a reproducible baseline and do not support closed-loop driving, safety or cross-dataset claims. Phase 2 should diagnose the decoder and stochastic state before increasing parameter count.

Dataset hash: `530ace9e649006e9679d5fe6a64b7aaf4e06fc72efc190e5baa992c791472bc5`. Best checkpoint hash: `50708850a4b20f197122f93149668bd5fa91815fed4c29bc61c2663c3dacc6f9`.
