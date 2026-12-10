# TFMC autotune

Validate many TFMC surrogates (DCR-fraction classifiers) at once, and optionally retrain the failing ones with an
Opus advisor proposing bounded config changes. One driver process handles all jobs and is the only thing that
submits to Slurm. Same design as the PNN version (`README_autotune_pnn.md`, `AUTOTUNE_PNN_HANDOFF.md`), whose
generic helpers it imports.

## Files

| File | Role |
|---|---|
| `autotune_tfmc.py` | The driver. Imports the generic helpers (Slurm polling, caps, patch validation, overview) from `autotune_pnn.py`. |
| `tfmc_stage.sbatch` | One Slurm stage: `train` (`tfmc_training.py --skip_closure`) or `validate` (loss curve + closure + `summary.txt`). Used by the driver; also runs by hand with `bash`. |

Outside this folder: `ML/TFMC/tfmc_training_closure_mpl.py` writes `summary.txt` (`write_validation_summary`);
`ML/TFMC/tfmc_training.py` has the new `--skip_closure` flag, so training and validation stay separate stages.

## Quick start

Run from the repo root, inside the GOLLUM conda env:

```bash
# 1. pick jobs: configs + regex on TFMC job ids, or a jobs file (<config> [region] <job> per line)
python user/ricardo/nnlo_reweighting/autotune_tfmc.py configs/unbinned_v9_rate/unbinned_*_rate.yaml --match 'DY_LO$' --list

# 2. see what would happen: stages to submit, or the verdict if summary.txt exists (submits nothing, writes nothing)
python user/ricardo/nnlo_reweighting/autotune_tfmc.py configs/unbinned_v9_rate/unbinned_*_rate.yaml --match 'DY_LO$' --dry-run

# 3. validate (default): train what is untrained, validate, write an overview
python user/ricardo/nnlo_reweighting/autotune_tfmc.py configs/unbinned_v9_rate/unbinned_2018_rate.yaml --match 'DY_LO$' \
    --max-running 8 --run-name tfmc_first_round

# 4. retrain failing jobs with the advisor loop
python user/ricardo/nnlo_reweighting/autotune_tfmc.py configs/unbinned_v9_rate/unbinned_2018_rate.yaml --match 'DY_LO$' --autotune
```

The driver stays alive for the whole run (it polls Slurm and submits as space frees up), so start it in `tmux`.
Run one era first to check the real closure and `summary.txt` before running all four.

## What it does per job

1. Training, only if there is no `done` marker in the model folder (`short`, 8 h). A `checkpoint` file does not
   count: it already exists after the first improving epoch of a running training.
2. Validation, only if the job was just trained, `summary.txt` is missing, or `--revalidate` is given (`rapid`, 15 min).
3. Verdict from `summary.txt`. With `--autotune`, a failing job goes to the advisor, which returns a JSON patch;
   the patched job is trained as `<job>_it<N>` in a generated config copy and validated again, until it converges,
   stops improving, reaches `--max-iterations`, or the advisor says stop.

There is no ICP stage. The scaler (`extras.use_scaler`) must already exist; otherwise the driver stops with an error.
Stages are chained with `afterok`, so a failed training cancels its validation and the job is marked failed.

## The closure summary

`summary.txt` has a `[loss]` block (epochs, best epoch, best validation loss, validation minus training gap) and one
row per (class, feature) of DCR closure on the held-out c2st partition, which is not used in training:

| Column | Meaning |
|---|---|
| `yield_ratio` | sum(pred) / sum(truth) of the class DCR histogram |
| `chi2_ndf`, `max_pull` | pulls (pred - truth) / sigma over bins with at least 20 events |
| `max_rel_dev` | max abs(pred / truth - 1) over bins with relative truth statistical error below 5% |

Unlike the PNN, the classes come from different samples, but pred and truth still use the same events. The pull
error is therefore the empirical sampling variance of (pred - truth), sum w^2 (y - pred)^2, which gives
chi2_ndf of about 1 for a correct model. The truth sum w^2 would overstate the scatter for the dominant class.

## Outputs

| What | Where |
|---|---|
| Overview, one line per job (status, iteration, worst closure numbers, note) | `<output_directory>/autotune_tfmc/overview_<run-name>.txt` |
| Per-TFMC closure summary | `www/TFMC_training_closure/<version>/<region>/<job>/summary.txt` |
| Closure plots | same folder; loss plots in `www/TFMC_losses/` |
| Autotune history per job | `<output_directory>/autotune_tfmc/<job>/iterations.jsonl` |
| Generated configs for retrainings | `configs/.../<config>_autotune_<job>_it<N>.yaml` (next to the original) |
| Slurm logs | `user/ricardo/logs/autotune/` |

`<output_directory>` is `user.output_directory` from `common/user.py`.

## Options

| Option | Default | Meaning |
|---|---|---|
| `configs` + `--match` | | Select TFMC jobs (`type: classifier`, `framework: tfmc`) from configs by regex on the job id. |
| `--jobs-file` | | Select jobs from a file instead. |
| `--list` / `--dry-run` | | Print the selection / the plan and stop. |
| `--autotune` | off | Enable advisor-driven retraining. Without it, the driver only validates. |
| `--revalidate` | off | Redo validation even where `summary.txt` exists. |
| `--max-running` | 20 | Max queued + running Slurm jobs, counted over all your jobs (ceiling 30). |
| `--max-submissions` | 150 | Max submissions in one run (ceiling 500). |
| `--max-iterations` | 4 | Max retrainings per job (ceiling 6). |
| `--plateau-iterations` | 2 | Stop a job if it did not improve over this many iterations. |
| `--max-chi2-ndf`, `--max-pull`, `--max-yield-dev` | 2.0, 4, 0.01 | Pass criteria (placeholder, see below). |
| `--run-name`, `--poll-seconds` | timestamp, 120 | Output naming and polling interval. |

## Safety limits

- Ceilings on `--max-running`, `--max-submissions` and `--max-iterations` are hard-coded; larger values are refused.
- Each base job has a lifetime submission cap (14), stored in `<output_directory>/autotune_tfmc/<job>/submissions.txt`.
- The advisor can only change allowlisted knobs within bounds (`ALLOWED_KNOBS` in the driver): network size and
  activation, dropout, L1/L2, `g_prior_l2` (only effective with `set_logit_priors`), epochs, learning rate and
  phase-out, batch size, stratified batching, early stopping. Anything else stops the job.
- Retrainings get new job ids and config copies; existing models and configs are never overwritten.
- To let Claude run it without approving each Slurm call, allow only the driver plus `squeue`/`sacct`, never `sbatch`.

## Restarting

Rerun the same command. Jobs with a `summary.txt` are not validated again, and autotune jobs continue from their
history. Validations that were still queued when the driver stopped would be submitted again, so wait for them or
cancel them first. A job whose autotune loop finished is skipped until its `iterations.jsonl` is deleted.

## Known limitations

- **Pass criteria are placeholders and untested on real models.** The synthetic check gave chi2_ndf of about 1.5
  for a perfect model, hence the default of 2.0. Calibrate on a few known-good TFMCs before relying on `--autotune`.
- **The closure script has not run on a real TFMC yet.** Only the summary writer and parser were checked on synthetic
  data. Run one era first.
- **Small classes.** Bins with fewer than 20 events are skipped, and `max_rel_dev` only covers bins with truth error
  below 5%, so rare backgrounds (e.g. Drell-Yan) are often barely covered. Look at their plots as well.
- **Request size not tuned.** Every stage asks for 16 CPUs and 64 GB. Check the real use of a few jobs
  (`sacct -j <id> -o Elapsed,TotalCPU,MaxRSS`) and reduce it; fair share is charged on what is allocated.
- **Duplicated event loop.** `autotune_tfmc.py` copies the main loop of `autotune_pnn.py`; a shared driver with a
  per-kind profile would remove that.
