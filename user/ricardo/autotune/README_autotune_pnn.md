# PNN autotune

Validate many PNN surrogates at once, and optionally retrain the failing ones with an Opus advisor proposing
bounded config changes. One driver process handles all jobs and is the only thing that submits to Slurm.

Design, decisions and pitfalls: see `AUTOTUNE_PNN_HANDOFF.md`.

## Files

| File | Role |
|---|---|
| `autotune_pnn.py` | The driver. |
| `pnn_stage.sbatch` | One Slurm stage: `icp`, `pnn` (training) or `validate` (loss curve + closure + `summary.txt`). Used by the driver; also runs by hand with `bash`. |
| `v6_symlinked_pnn_jobs.txt` | Jobs file with the 112 v6 PNNs symlinked into the v9 model folders. |
| `old/` | Earlier hard-coded scripts for the NNLO scale / shower trainings, superseded by the driver. |
| `autotune_tfmc.py`, `tfmc_stage.sbatch` | The TFMC version (separate, see `README_autotune_tfmc.md`). |

Outside this folder: `ML/PNN/pnn_training_closure_mpl.py` writes `summary.txt` and keeps each PNN's stored
training scaler; `ML/PNN/plot_loss_curve.py` has a `--jobs` filter.

## Quick start

Run from the repo root, inside the GOLLUM conda env:

```bash
# 1. pick jobs: configs + regex on PNN job ids, or a jobs file (<config> [region] <job> per line)
python user/ricardo/nnlo_reweighting/autotune_pnn.py configs/unbinned_v9_rate/unbinned_*_rate.yaml --match 'scales_nnlo$|_quad$' --list

# 2. see what would happen: stages to submit, or the verdict if summary.txt exists (submits nothing, writes nothing)
python user/ricardo/nnlo_reweighting/autotune_pnn.py configs/unbinned_v9_rate/unbinned_*_rate.yaml --match 'scales_nnlo$|_quad$' --dry-run

# 3. validate (default): train what is untrained, validate, write an overview
python user/ricardo/nnlo_reweighting/autotune_pnn.py --jobs-file user/ricardo/nnlo_reweighting/v6_symlinked_pnn_jobs.txt \
    --max-running 20 --run-name v6_calibration

# 4. retrain failing jobs with the advisor loop
python user/ricardo/nnlo_reweighting/autotune_pnn.py configs/unbinned_v9_rate/unbinned_2018_rate.yaml --match 'scales_nnlo$' --autotune
```

The driver stays alive for the whole run (it polls Slurm and submits as space frees up), so start it in `tmux`.
For long `--autotune` runs, consider running the driver itself as a small Slurm job (1 CPU, 2 GB, `medium`).

## What it does per job

1. ICP training, only if the ICP artifact is missing (`rapid`, 15 min).
2. PNN training, only if the PNN is not trained, i.e. has neither a `done` marker nor a `checkpoint` (`short`, 8 h).
3. Validation, only if the PNN was just trained, `summary.txt` is missing, or `--revalidate` is given (`rapid`, 15 min).
4. Verdict from `summary.txt`. With `--autotune`, a failing job goes to the advisor, which returns a JSON patch;
   the patched job is trained as `<job>_it<N>` in a generated config copy and validated again, until it converges,
   stops improving, reaches `--max-iterations`, or the advisor says stop.

Stages are chained with `afterok`, so a failed training cancels its validation and the job is marked failed.

## Outputs

| What | Where |
|---|---|
| Overview, one line per job (status, iteration, worst closure numbers, note) | `<output_directory>/autotune/overview_<run-name>.txt` |
| Per-PNN closure summary | `www/PNN_training_closure/<version>/<region>/<job>/summary.txt` |
| Closure plots | same folder; loss plots in `www/PNN_losses/<loss-prefix>/` |
| Autotune history per job | `<output_directory>/autotune/<job>/iterations.jsonl` |
| Generated configs for retrainings | `configs/.../<config>_autotune_<job>_it<N>.yaml` (next to the original) |
| Slurm logs | `user/ricardo/logs/autotune/` |

`<output_directory>` is `user.output_directory` from `common/user.py`.

## Options

| Option | Default | Meaning |
|---|---|---|
| `configs` + `--match` | | Select PNN jobs from configs by regex on the job id. |
| `--jobs-file` | | Select jobs from a file instead. |
| `--list` / `--dry-run` | | Print the selection / the plan and stop. |
| `--autotune` | off | Enable advisor-driven retraining. Without it, the driver only validates. |
| `--revalidate` | off | Redo validation even where `summary.txt` exists (e.g. summaries older than the scaler fix). |
| `--max-running` | 20 | Max queued + running Slurm jobs, counted over all your jobs (ceiling 30). |
| `--max-submissions` | 150 | Max submissions in one run (ceiling 500). |
| `--max-iterations` | 4 | Max retrainings per job (ceiling 6). |
| `--plateau-iterations` | 2 | Stop a job if it did not improve over this many iterations. |
| `--max-chi2-ndf`, `--max-pull`, `--max-yield-dev` | 1.5, 3, 0.01 | Pass criteria (placeholder, see below). |
| `--loss-prefix`, `--run-name`, `--poll-seconds` | `autotune`, timestamp, 120 | Output naming and polling interval. |

## Safety limits

- Ceilings on `--max-running`, `--max-submissions` and `--max-iterations` are hard-coded; larger values are refused.
- Each base job has a lifetime submission cap (15), stored in `<output_directory>/autotune/<job>/submissions.txt`.
- The advisor can only change allowlisted knobs within bounds (`ALLOWED_KNOBS` in the driver): network size and
  activation, epochs, learning rate and phase-out, weight decay, L1/L2, early stopping. Anything else stops the job.
- Retrainings get new job ids and config copies; existing models and configs are never overwritten.
- To let Claude run it without approving each Slurm call, allow only the driver plus `squeue`/`sacct`, never `sbatch`.

## Restarting

Rerun the same command. Jobs with a `summary.txt` are not validated again, and autotune jobs continue from their
history. Validations that were still queued when the driver stopped would be submitted again, so wait for them or
cancel them first. A job whose autotune loop finished is skipped until its `iterations.jsonl` is deleted.

## Known limitations

- **Pass criteria are placeholders.** Truth and prediction come from the same events, so `chi2_ndf` and `max_pull`
  (based on the truth's own statistical error) are far too small. A relative non-closure metric is planned; until
  then, judge by `max_rel_dev` in the overview.
- **Request size not tuned.** Every stage asks for 16 CPUs and 64 GB. Check the real use of a few validation jobs
  (`sacct -j <id> -o Elapsed,TotalCPU,MaxRSS`) and reduce it; fair share is charged on what is allocated.
