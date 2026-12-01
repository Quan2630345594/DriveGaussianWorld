# RSSM Phase 1

Completed 2026-12-01. Training stopped at step 7,400 for validation plateau, best checkpoint step 5,400. Training took 430.3 seconds. Final held-out test, two fixed rollout GIFs, learning curve and report are complete. Final test suite: 47 passed. Current data windows: train 6,481, validation 416, test 798. This stage establishes the full-cache baseline; model architecture is unchanged.

Server: `114.214.215.13`, project `/home/tiger/Disk/DriveGaussianWorld`.
Python: `/home/tiger/ProgramFiles/miniconda3/envs/parkings/bin/python` with `PYTHONNOUSERSITE=1`.
Run directory: `runs/rssm_phase1_20261201`; console: `runs/rssm_phase1_20261201.console.log`.

Protocol: all 20 cached KITTI logs, 16/2/2 train/val/test, no test-based tuning. Hidden 256, stochastic 64, history 4, horizon 8, batch 16, FP32, seed 42, AdamW lr 0.0003. At stride 1, eight steps correspond to approximately 0.8 seconds, not the earlier subsampled pilot horizon. Max 20,000 updates or 18,000 seconds cumulative training; validate every 200 updates, patience 10, min delta 0.0001. One physical GPU 0, allocator cap 15% of 48GB. Sampler draws windows with replacement. Save best and resumable last checkpoint, optimizer/scaler/RNG/sampler states; final test only after validation selection. Two fixed held-out-log prediction GIFs.

User requests stopping work at Codex 5-hour usage limit and continuing after allowance resets. Heartbeat automation id `rssm`, every 30 minutes, checks actual account usage before continuing. Local app/scheduler must be available; exhausted model allowance can delay wakeups. No claim of continuous monitoring while unavailable. Before starting anything inspect existing processes, status and stage_status; never launch duplicate training. Create `STOP` inside the run directory for graceful checkpointed pause. Remove STOP only when authorized work can resume, then run `CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONPATH=. <python> scripts/run_phase1.py --resume`. Time-budget exhaustion is a hard experiment stop: evaluate the selected best checkpoint and report the limit; do not silently enlarge its budget.

Completed stage requires training summary, best/last checkpoints, held-out baseline comparison, GIFs, curve, resource statistics, honest result report, code commit and temporary fixture cleanup. Preserve server's pre-existing staged LICENSE deletion and output/.gitkeep addition. Pause heartbeat once stage is complete.

## Completion

No continuation or automatic training restart is needed: Phase 1 is complete. Heartbeat automation `rssm` was paused after successful stage completion. Results: `docs/PHASE1_RESULTS.md`; public experiment artifacts: `docs/experiments/rssm_phase1_20261201/`. Best/last weights remain under the run directory on both server and local workspace. No Phase 2 work is authorized by this stage.
