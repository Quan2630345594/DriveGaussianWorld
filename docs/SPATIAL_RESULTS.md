# Spatial RSSM: functional prediction repair

This experiment replaces the image head and training objective of the full-cache baseline. It studies short-horizon conditional RGB prediction with a DGGT-informed continuous RSSM. It does not implement Dreamer policy learning, dense Gaussian rendering, or closed-loop driving.

## Diagnosis and changes

On all 416 validation windows, the old RSSM prior achieved 14.2947 dB, its future-reading posterior oracle 14.2948 dB, and last-frame persistence 14.2900 dB. Even the oracle failed to reconstruct meaningful motion. RGB change from the anchor was only 0.00212 mean absolute intensity. This implicated the globally pooled residual decoder; merely increasing training duration was not justified.

The spatial decoder retains the last two observed images. A condition MLP maps RSSM features and cumulative motion to 16 channels; the resulting 22-channel image tensor passes through a 32/48/64-channel convolutional encoder and an upsampling decoder. The output is an inverse sampling flow (±24 horizontal and ±8 vertical pixels) and a bounded RGB residual (±0.1). Each future image samples the last observed image directly. A zero-initialized output starts at identity.

Historical acceleration, yaw rate and dt now enter the observer, with strictly history-only transitions. Training supervises both posterior reconstruction and an independent prior open-loop rollout, adding RGB MSE with weight 2 and balanced KL with weight 0.01. Gaussian attributes and ego displacement retain separate heads. The old head remains only for legacy RSSM checkpoints and controlled comparisons.

V1 passed the numeric prediction checks but stretched objects in fixed validation windows. V2 adds flow smoothness, curvature and a penalty on local inverse-map Jacobian determinants below 0.1. The weight is 0.05 on both posterior and prior paths. This encourages locally regular image sampling, not physically correct 3D scene flow. The combined changes are not an isolated ablation proving the contribution of each component.

## Protocol

The dataset is unchanged: 20 KITTI logs, 7,915 frames, causal DGGT context ≤4, width 280, stride 1. Whole-log train/val/test splits contain 16/2/2 logs and 6,481/416/798 overlapping windows. Models use history4, horizon8 (≈0.83 seconds), h256/z64, batch16, AdamW lr0.0003, FP32 and seed42. V1 and V2 each have a 6,000-update or 3,600-second budget, validation every200, patience8 and min_delta0.0005. Only one physical GPU is used, with experiments and diagnostics executed serially.

Best checkpoints are selected by fixed-seed prior validation reconstruction loss. The diagnostic table uses prior distribution means; the standard evaluator separately reports seeded stochastic predictions and five trajectory samples. A posterior oracle reads future observations and is never a deployable prediction score.

The engineering checks were declared before the spatial validation diagnosis: prior PSNR ≥ persistence+0.5dB, lower RGB L1, improvement on both validation logs, visible motion in fixed examples, nontrivial finite action response, and no dependence on future observations. These are acceptance checks for a small predictive system, not paper-level evidence of generalization.

## Results

V2 is the default: its PSNR is effectively unchanged from V1, while local inverse-map folding falls from **5.21% to 0.10%**. RGB L1 is slightly worse than V1; this is a quality tradeoff, not an across-the-board improvement. Fixed-window review shows less severe stretching and observable background motion. Foreground vehicles still blur or expand incorrectly at the far horizon, and newly visible content remains unreliable.

| Validation, prior mean | PSNR dB ↑ | RGB L1 ↓ | Local fold cells ↓ |
|---|---:|---:|---:|
| Last-frame persistence | 14.2900 | 0.12601 | — |
| Legacy RSSM | 14.2947 | 0.12598 | — |
| Spatial V1 | 17.1874 | 0.09305 | 5.212% |
| Spatial V2 | 17.1827 | 0.09483 | 0.100% |

V2 improves PSNR by **2.89dB** and lowers RGB L1 by **24.75%** versus persistence. Validation logs 0013 and 0056 improve by 2.76 and 2.95dB respectively. RGB image-gradient error falls from 0.08811 to 0.07154. Flow TV decreases from V1's 0.46767 to 0.22193. Fold fraction measures nonpositive local pixel-cell Jacobian determinants; it is not a 3D geometry metric or guarantee of global invertibility.

The posterior oracle scores 17.1851dB, close to the deployable prior mean. Zeroing the decoder's projected latent feature lowers PSNR to 15.0154dB, with mean RGB change 0.09437. This establishes output dependency under an out-of-distribution intervention; a retrained ablation is needed to attribute architecture benefit. Yaw+0.3rad/s changes RGB by 0.07174 on average. Neither observation proves calibrated stochastic futures or counterfactual accuracy.

| Validation, seeded stochastic prediction | V2 | Analytic/persistence reference |
|---|---:|---:|
| PSNR dB ↑ | 17.1800 | 14.2900 |
| Gaussian pseudo-surface distance m ↓ | 2.0548 | 2.1329 |
| Ego ADE m ↓ | 0.0996 | **0.0678** |

The analytic rigid Gaussian warp scores 3.8163m, a separate geometric reference. **Ego prediction does not improve over analytic motion.** RGB/geometry heads remain independent and geometric support may differ. Five-sample trajectory statistics and per-horizon PSNR are in validation_metrics.json. The visual-prediction engineering checks pass; foreground dynamics and ego quality remain unresolved research work.

After selecting V2, one additional evaluation on the previously observed test logs gives PSNR18.9586 versus persistence15.7805dB, RGB L1 0.07825 versus0.11524, pseudo-surface distance1.8750 versus1.9722m, and egoADE0.3219 versus0.0538m. These **known-log diagnostics** confirm the ego weakness and must not be presented as new independent generalization evidence. No configuration changes were made from these diagnostic results.

## Resources, verification and artifacts

V1 and V2 have **740,329 parameters**, compared with1,054,495 in the legacy baseline. Each spatial run used only physical GPU2, with no concurrent GPU experiment. V1 took733.3s; V2 took716.9s, with best step6000, peak PyTorch allocation772.7MiB and reservation796.0MiB. CUDA context and other users' processes are excluded. The allocator cap was15% of one card, not an exclusive reservation.

The local and server suites each pass51tests. A two-window CUDA smoke check has finite FP16/BF16 losses and gradients, and the old checkpoint still loads strictly. STOP/resume remains covered by the exact recovery regression. CUDA PyTorch2.4.1+cu124 is retained. Both runs' logs, best/last checkpoints and training metadata are preserved under runs/ locally and on the server; small artifacts are committed under [V1](experiments/rssm_spatial_v1_20261201/) and [V2](experiments/rssm_spatial_v2_20261201/). Temporary fixtures are removed.

![Validation selection and per-horizon prediction](experiments/rssm_spatial_v2_20261201/comparison.png)

GIF columns are true future, prior prediction, persistence, and yaw-perturbed prediction (no counterfactual truth). Each log uses its middle window, independent of output quality. Eight future frames play at300ms/frame for inspection, slower than real time.

![Validation log0013](experiments/rssm_spatial_v2_20261201/visualizations/val_0.gif)
![Validation log0056](experiments/rssm_spatial_v2_20261201/visualizations/val_1.gif)

## Reproduction

```bash
# CUDA-enabled environment and causal cache are described in the README.
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/run_spatial.py
# On checkpointed interruption, remove runs/rssm_spatial_v2_20261201/STOP before:
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/run_spatial.py --resume
# V1 comparison: same budget/seed, no flow regularizer.
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/run_spatial.py \
  --config configs/rssm_spatial_v1.json --output runs/rssm_spatial_v1_20261201
# Plot committed records without training or loading data/weights.
pip install -e '.[analysis]'
python scripts/plot_prediction_results.py --runs \
  docs/experiments/rssm_phase1_20261201 \
  docs/experiments/rssm_spatial_v1_20261201 \
  docs/experiments/rssm_spatial_v2_20261201 --output runs/comparison.png
```

Only run one experiment at a time. The runner locks its output, retains resumable state, stops on budget/plateau, performs validation only, and writes numeric quality checks. A human must inspect the fixed-window GIFs; metrics alone cannot accept visual quality. Existing completed outputs are reused for diagnostics; choose a new output directory for a genuinely new training run. Raw data and checkpoints are not distributed in Git. Dataset and checkpoint hashes are in validation_diagnosis.json; final reproduction-source hashes are in source_manifest.json.


## Evaluation boundaries

The old baseline's test logs were already inspected before this repair. Any subsequent result on those logs is a **known-log diagnostic**, not a new blind test. V2 selection uses validation only. A new untouched dataset or recording split is required for independent confirmation; neighboring routes from the same day are not a cross-dataset result. Overlapping windows are correlated, so window counts do not imply independent samples or statistical significance.

Future actions are motion-derived acceleration and yaw rate, not issued controls. A yaw-rate perturbation checks model sensitivity without counterfactual ground truth; it cannot prove causal control accuracy. The RGB head is a learned image warp with residuals and cannot reliably generate disoccluded or offscreen content. Geometry metrics compare DGGT pseudo-labels, and RGB/geometry are not constrained by a common renderer. Ego residuals must be compared to the analytic baseline separately; better RGB does not imply better trajectory prediction. Single-seed short-horizon low-resolution results are insufficient for long-horizon or autonomous-driving claims.
