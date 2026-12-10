#!/usr/bin/env python
"""Validate (and optionally autotune) many TFMC (DCR-fraction classifier) jobs from one driver process.

Same design as autotune_pnn.py (whose generic helpers are imported): per job, sequentially, training (if not done)
-> validation (loss curve + closure + summary.txt); by default only a verdict per job. With --autotune, failing
jobs enter the loop: an Opus advisor proposes a bounded config patch, the patched job is retrained as <job>_it<N>
and validated again, until converged / plateau / max iterations / advisor stop.
No ICP stage: the scaler must already exist.

Run from the repo root inside the GOLLUM conda env, e.g.:
    python user/ricardo/nnlo_reweighting/autotune_tfmc.py configs/unbinned_v9_rate/unbinned_*_rate.yaml --match 'DY_LO$' --dry-run
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import re
import subprocess
import sys
import time

import yaml

sys.path.insert(0, ".")
sys.path.insert(0, "user/ricardo/nnlo_reweighting")
import common.user as user
from autotune_pnn import (CEILING_MAX_ITERATIONS, CEILING_MAX_RUNNING, CEILING_MAX_SUBMISSIONS, RUNNING_STATES, JobState,
                          apply_patch, count_queued_jobs, find_job, poll_states, read_submission_count, run_command,
                          validate_patch)
import autotune_pnn

logger = logging.getLogger("autotune_tfmc")

STAGE_SBATCH = "user/ricardo/nnlo_reweighting/tfmc_stage.sbatch"
# lifetime submissions per base job: (training + validation) per iteration
PER_JOB_MAX_SUBMISSIONS = 2 * (CEILING_MAX_ITERATIONS + 1)
STAGE_RESOURCES = {"train": ("08:00:00", "short"), "validate": ("00:15:00", "rapid")}

# dotted knob -> (type, lower, upper) or (type, allowed values); only knobs that tfmc_training.py really reads.
ALLOWED_KNOBS = {
    "model.hidden_layers": ("layers", 16, 512),
    "model.activation": ("choice", ("relu", "tanh", "swish", "elu", "gelu")),
    "model.dropout_rate": ("float", 0.0, 0.5),
    "model.l1": ("float", 0.0, 1e-3),
    "model.l2": ("float", 0.0, 1e-3),
    "model.g_prior_l2": ("float", 0.0, 1.0),  # only read if set_logit_priors is true
    "optim.epochs": ("int", 50, 1000),
    "optim.phaseout_epochs": ("int", 0, 1000),
    "optim.learning_rate": ("float", 1e-5, 5e-2),
    "runtime.batch_size": ("choice", (4096, 8192, 16384, 32768, 65536, 131072)),
    "runtime.stratified": ("choice", (True, False)),
    "early_stopping.patience": ("int", 5, 150),
    "early_stopping.min_delta": ("float", 0.0, 1e-2),
    "early_stopping.warmup_epochs": ("int", 0, 300),
}
autotune_pnn.ALLOWED_KNOBS = ALLOWED_KNOBS  # validate_patch reads the module-level table


def select_jobs(arguments: argparse.Namespace) -> list[tuple[str, str]]:
    """(config, tfmc job id) pairs from --jobs-file lines (<config> [region] <job>) or from configs filtered by --match."""
    if arguments.jobs_file:
        with open(arguments.jobs_file) as jobs_file:
            tokens = [line.split() for line in jobs_file if line.strip() and not line.startswith("#")]
        return [(line_tokens[0], line_tokens[-1]) for line_tokens in tokens]
    pattern = re.compile(arguments.match)
    selected = []
    for config_path in arguments.configs:
        with open(config_path) as config_file:
            raw_config = yaml.safe_load(config_file)
        selected += [(config_path, job["id"]) for job in raw_config["jobs"]
                     if job.get("type") == "classifier" and job.get("framework") == "tfmc" and pattern.search(job["id"])]
    return selected


def make_state(config_path: str, job_id: str) -> JobState:
    """Load config + history of one base job (JobState.pnn_root holds the TFMC model root here)."""
    with open(config_path) as config_file:
        raw_config = yaml.safe_load(config_file)
    base_block = find_job(raw_config, job_id)
    if base_block.get("type") != "classifier" or base_block.get("framework") != "tfmc":
        raise ValueError(f"{job_id} in {config_path} is not a TFMC job")
    version, region = raw_config["version"], base_block["region"]
    state = JobState(
        config_path=config_path, base_job_id=job_id, raw_config=raw_config, base_block=base_block,
        pnn_root=os.path.join(user.model_directory, version, region, "TFMC"),
        summary_root=os.path.join(user.plot_directory, "TFMC_training_closure", version, region),
        history_dir=os.path.join(user.output_directory, "autotune_tfmc", job_id),
    )
    history_path = os.path.join(state.history_dir, "iterations.jsonl")
    if os.path.exists(history_path):
        with open(history_path) as history_file:
            state.history = [json.loads(line) for line in history_file]
    if state.history:
        last = state.history[-1]
        if last["stop_reason"]:
            state.status, state.note = "stopped", f"finished earlier ({last['stop_reason']}), delete {history_path} to restart"
            state.metrics = last["metrics"]
        else:
            state.iteration, state.cumulative_patch = len(state.history), last["next_patch"]
    return state


def is_trained(model_dir: str) -> bool:
    """Only the done marker counts: the best-checkpoint file exists already after the first epochs of a running training."""
    return os.path.exists(os.path.join(model_dir, "done"))


def planned_stages(state: JobState) -> list[str]:
    """Stages still needed for the current iteration, in dependency order."""
    scaler_id = state.base_block.get("extras", {}).get("use_scaler")
    if scaler_id:
        scaler_file = os.path.join(os.path.dirname(state.pnn_root), "Scaler", find_job(state.raw_config, scaler_id)["output"]["filename"])
        if not os.path.exists(scaler_file):
            raise FileNotFoundError(f"Scaler {scaler_file} missing for {state.current_job_id}; train it first")
    stages = []
    if not is_trained(os.path.join(state.pnn_root, state.current_job_id)):
        stages.append("train")
    if "train" in stages or state.force_validate or not os.path.exists(state.summary_path):
        stages.append("validate")
    return stages


def submit_chain(state: JobState, stages: list[str]) -> list[str]:
    """Submit the stages as an afterok chain; returns the Slurm ids."""
    if state.iteration > 0 and not os.path.exists(state.current_config):
        write_iteration_config(state)
    os.makedirs(state.history_dir, exist_ok=True)
    slurm_ids = []
    for stage in stages:
        time_limit, qos = STAGE_RESOURCES[stage]
        # --kill-on-invalid-dep: otherwise a failed upstream job leaves dependents PENDING forever
        command = ["sbatch", "--parsable", "--kill-on-invalid-dep=yes", f"--job-name={stage}_{state.current_job_id}"[:60],
                   f"--time={time_limit}", f"--qos={qos}", "--export=NONE"]
        if slurm_ids:
            command.append(f"--dependency=afterok:{slurm_ids[-1]}")
        command += [STAGE_SBATCH, stage, state.current_config, state.current_job_id]
        slurm_ids.append(run_command(command).strip().split(";")[0])
        new_count = read_submission_count(state) + 1  # read before open("w") truncates the file
        with open(state.submissions_path, "w") as count_file:
            count_file.write(str(new_count))
        logger.info("submitted %-8s %s -> %s", stage, state.current_job_id, slurm_ids[-1])
    return slurm_ids


def patched_block(state: JobState) -> dict:
    """Base job block with the cumulative patch applied."""
    block = copy.deepcopy(state.base_block)
    apply_patch(block, state.cumulative_patch, state.raw_config.get("defaults", {}).get("early_stopping", {}))
    return block


def write_iteration_config(state: JobState) -> None:
    """Copy the config with the patched job appended; written next to the original so YAML includes still resolve."""
    new_job = patched_block(state)
    new_job["id"] = state.current_job_id
    if new_job["optim"].get("phaseout_epochs", 0) > new_job["optim"].get("epochs", 300):
        raise ValueError(f"{state.current_job_id}: phaseout_epochs > epochs after patch {state.cumulative_patch}")
    raw_config = copy.deepcopy(state.raw_config)
    raw_config["jobs"].append(new_job)
    with open(state.current_config, "w") as new_file:
        yaml.safe_dump(raw_config, new_file, sort_keys=False)


def parse_summary(summary_path: str) -> dict:
    """Parse summary.txt into loss stats and closure rows (one per class and feature)."""
    summary = {"loss": {}, "rows": []}
    row_pattern = re.compile(r"^(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)$")
    with open(summary_path) as summary_file:
        for line in summary_file:
            if line.startswith("n_epochs="):
                summary["loss"] = {key: float(value) for key, value in (item.split("=") for item in line.split())}
            match = row_pattern.match(line.strip())
            if match and not line.startswith(("#", "class")):
                class_name, feature, yield_ratio, chi2_ndf, max_pull, max_rel_dev = match.groups()
                summary["rows"].append({"base_point": class_name, "feature": feature, "yield_ratio": float(yield_ratio),
                                        "chi2_ndf": float(chi2_ndf), "max_pull": float(max_pull),
                                        "max_rel_dev": float(max_rel_dev)})
    if not summary["rows"]:
        raise RuntimeError(f"No closure rows parsed from {summary_path}")
    return summary


def ask_advisor(state: JobState, arguments: argparse.Namespace) -> dict:
    """Ask Opus (headless Claude Code) for a bounded patch; returns {'diagnosis', 'action', 'patch'}."""
    with open(state.summary_path) as summary_file:
        summary_text = summary_file.read()
    job_block = patched_block(state)
    knob_text = json.dumps({key: list(spec[1:]) for key, spec in ALLOWED_KNOBS.items()}, indent=1)
    history_text = json.dumps([{key: entry[key] for key in ("iteration", "job_id", "patch", "metrics", "loss")} for entry in state.history], indent=1)
    prompt = f"""You are advising on training a multiclass classifier (TFMC) that predicts, per event, the fraction of the
differential cross-section carried by each process class ({', '.join(job_block['data']['classes'])}) in dileptonic ttbar analyses.
The network outputs class probabilities; the DCR (differential cross-section ratio) per class is derived from them, and
the likelihood fit depends on the DCR being accurate, also for small background classes. Closure compares the
weighted predicted DCR histogram of each class with the weighted truth histogram per feature, on a partition not used in training.
Per (class, feature): chi2_ndf and max_pull use the empirical sampling variance sum w^2 (y-pred)^2, so chi2_ndf ~ 1 for a
correct model; max_rel_dev is the largest |pred/truth-1| in bins with <5% statistical error on the truth.
Success: worst chi2_ndf < {arguments.max_chi2_ndf}, worst max_pull < {arguments.max_pull}, worst |yield_ratio-1| < {arguments.max_yield_dev}.
The learning rate is constant for (epochs - phaseout_epochs) epochs, then decays linearly to zero over phaseout_epochs
(phaseout_epochs must not exceed epochs). Early stopping acts on the validation loss (weighted cross-entropy).
runtime.stratified builds batches with equal numbers of events per class (oversampling small classes), which helps small classes.
model.g_prior_l2 only has an effect if set_logit_priors is true.
You may only change these knobs (name: [type-specific bounds]):
{knob_text}
Current job block:
{yaml.safe_dump(job_block, sort_keys=False)}
History of earlier iterations (patches are cumulative):
{history_text}
Latest validation summary:
{summary_text}
Reply with ONLY a JSON object: {{"diagnosis": "<two sentences>", "action": "patch" or "stop", "patch": {{"<knob>": <value>, ...}}}}.
Use "stop" if the remaining problem cannot be fixed with these knobs (say what would be needed in the diagnosis)."""
    # run outside the repo so the advisor answers from the prompt instead of exploring the codebase
    reply = run_command(["claude", "-p", "--model", "opus"], input_text=prompt, working_dir=os.path.dirname(state.summary_path))
    advice = json.loads(reply[reply.index("{"): reply.rindex("}") + 1])
    advice["patch"] = validate_patch(advice.get("patch", {}))
    return advice


def evaluate(state: JobState, arguments: argparse.Namespace) -> None:
    """Read the current summary; set the verdict, or (with --autotune) advance to the next iteration."""
    summary = parse_summary(state.summary_path)
    state.metrics = autotune_pnn.closure_metrics(summary)
    converged = autotune_pnn.is_converged(state.metrics, arguments)
    if not arguments.autotune:
        state.status = "passed" if converged else "failed"
        return

    entry = {"iteration": state.iteration, "job_id": state.current_job_id, "patch": copy.deepcopy(state.cumulative_patch),
             "metrics": state.metrics, "loss": summary["loss"], "next_patch": state.cumulative_patch}
    stop_reason = None
    if converged:
        stop_reason = "converged"
    elif state.iteration >= arguments.max_iterations:
        stop_reason = "max iterations reached"
    elif len(state.history) >= arguments.plateau_iterations:
        recent = min(item["metrics"]["worst_chi2_ndf"] for item in state.history[-arguments.plateau_iterations + 1:] + [entry])
        earlier = min(item["metrics"]["worst_chi2_ndf"] for item in state.history[:-arguments.plateau_iterations + 1])
        if recent >= 0.98 * earlier:
            stop_reason = "plateau"

    if stop_reason is None:
        state.history.append(entry)  # advisor sees the current iteration in the history
        try:
            advice = ask_advisor(state, arguments)
        except (subprocess.CalledProcessError, ValueError) as error:  # external boundary: advisor call / reply format
            advice = {"action": "stop", "diagnosis": f"advisor error: {error}", "patch": {}}
        state.history.pop()
        entry["diagnosis"] = advice.get("diagnosis", "")
        if advice.get("action", "stop") != "patch":
            stop_reason = "advisor stop"
        else:
            state.cumulative_patch = {**state.cumulative_patch, **advice["patch"]}
            entry["next_patch"] = state.cumulative_patch
    entry["stop_reason"] = stop_reason

    os.makedirs(state.history_dir, exist_ok=True)
    with open(os.path.join(state.history_dir, "iterations.jsonl"), "a") as history_file:
        history_file.write(json.dumps(entry) + "\n")
    state.history.append(entry)
    if stop_reason:
        best = min(state.history, key=lambda item: item["metrics"]["worst_chi2_ndf"])
        state.status = "passed" if stop_reason == "converged" else "stopped"
        state.note = f"{stop_reason}; best iteration {best['job_id']}"
    else:
        state.iteration += 1
        state.status = "ready"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("configs", nargs="*", help="YAML configs to select TFMC jobs from (with --match)")
    parser.add_argument("--match", default=None, help="Regex on TFMC job ids (re.search)")
    parser.add_argument("--jobs-file", default=None, help="File with one '<config> [region] <tfmc_job>' per line, instead of configs + --match")
    parser.add_argument("--list", action="store_true", help="Print the selected jobs and exit")
    parser.add_argument("--dry-run", action="store_true", help="Print planned stages / verdicts per job; no submission, no advisor")
    parser.add_argument("--revalidate", action="store_true", help="Redo the validation of iteration 0 even if summary.txt exists")
    parser.add_argument("--autotune", action="store_true", help="Enable advisor-driven retraining of failing jobs (default: validate only)")
    parser.add_argument("--max-running", type=int, default=20, help=f"Max queued+running Slurm jobs of the user (ceiling {CEILING_MAX_RUNNING})")
    parser.add_argument("--max-submissions", type=int, default=150, help=f"Max submissions in this run (ceiling {CEILING_MAX_SUBMISSIONS})")
    parser.add_argument("--max-iterations", type=int, default=4, help=f"Max advisor-driven retrainings per job (ceiling {CEILING_MAX_ITERATIONS})")
    parser.add_argument("--plateau-iterations", type=int, default=2, help="Stop a job if worst chi2_ndf did not improve for this many iterations")
    parser.add_argument("--max-chi2-ndf", type=float, default=2.0)
    parser.add_argument("--max-pull", type=float, default=4.0)
    parser.add_argument("--max-yield-dev", type=float, default=0.01)
    parser.add_argument("--run-name", default=time.strftime("%Y%m%d_%H%M%S"), help="Name of the overview file")
    parser.add_argument("--poll-seconds", type=int, default=120)
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if bool(arguments.jobs_file) == bool(arguments.match):
        parser.error("give exactly one of --jobs-file or (configs + --match)")
    if arguments.max_running > CEILING_MAX_RUNNING or arguments.max_submissions > CEILING_MAX_SUBMISSIONS \
            or arguments.max_iterations > CEILING_MAX_ITERATIONS:
        parser.error(f"ceilings: --max-running <= {CEILING_MAX_RUNNING}, --max-submissions <= {CEILING_MAX_SUBMISSIONS}, "
                     f"--max-iterations <= {CEILING_MAX_ITERATIONS}")
    if arguments.plateau_iterations < 2:
        parser.error("--plateau-iterations must be at least 2")

    selected = select_jobs(arguments)
    if not selected:
        raise RuntimeError("No TFMC jobs selected")
    if arguments.list:
        for config_path, job_id in selected:
            print(f"{config_path} {job_id}")
        print(f"# {len(selected)} jobs")
        return

    states = [make_state(config_path, job_id) for config_path, job_id in selected]
    for state in states:
        state.force_validate = arguments.revalidate and state.iteration == 0
    if arguments.dry_run:
        for state in states:
            if state.status != "ready":
                logger.info("[dry-run] %-40s %s", state.base_job_id, state.note)
                continue
            stages = planned_stages(state)
            if stages:
                logger.info("[dry-run] %-40s would submit %s (iteration %d)", state.current_job_id, " -> ".join(stages), state.iteration)
            else:
                evaluate(state, argparse.Namespace(**{**vars(arguments), "autotune": False}))
                logger.info("[dry-run] %-40s summary exists: %s (worst chi2_ndf %.3f, rel_dev %.4f at %s)", state.current_job_id,
                            state.status, state.metrics["worst_chi2_ndf"], state.metrics["worst_rel_dev"], state.metrics["worst_rel_dev_where"])
        return

    os.makedirs("user/ricardo/logs/autotune", exist_ok=True)
    overview_dir = os.path.join(user.output_directory, "autotune_tfmc")
    os.makedirs(overview_dir, exist_ok=True)
    overview_path = os.path.join(overview_dir, f"overview_{arguments.run_name}.txt")
    logger.info("%d jobs selected; overview: %s", len(states), overview_path)
    n_submitted = 0

    while any(state.status in ("ready", "waiting") for state in states):
        # 1. collect finished chains (one sacct call for everything in flight)
        waiting = [state for state in states if state.status == "waiting"]
        slurm_states = poll_states([slurm_id for state in waiting for slurm_id in state.slurm_ids])
        for state in waiting:
            chain_states = [slurm_states.get(slurm_id, "PENDING") for slurm_id in state.slurm_ids]
            if any(chain_state.startswith(RUNNING_STATES) for chain_state in chain_states):
                continue
            state.slurm_ids = []
            if all(chain_state == "COMPLETED" for chain_state in chain_states):
                state.status = "ready"
            else:
                state.status, state.note = "failed", f"slurm: {chain_states}, see user/ricardo/logs/autotune"

        # 2. evaluate ready jobs with nothing left to run; submit the others while capacity allows
        queued = count_queued_jobs()
        for state in states:
            if state.status != "ready":
                continue
            stages = planned_stages(state)
            if not stages:
                try:
                    evaluate(state, arguments)
                except (RuntimeError, ValueError, OSError) as error:  # one bad summary must not stop the other jobs
                    state.status, state.note = "failed", f"evaluation error: {error}"
                continue
            if read_submission_count(state) + len(stages) > PER_JOB_MAX_SUBMISSIONS:
                state.status, state.note = "stopped", f"per-job submission cap {PER_JOB_MAX_SUBMISSIONS} reached"
                continue
            if n_submitted + len(stages) > arguments.max_submissions:
                state.status, state.note = "stopped", f"run submission cap {arguments.max_submissions} reached"
                continue
            if queued + len(stages) > arguments.max_running:
                continue  # wait for capacity
            state.slurm_ids = submit_chain(state, stages)
            state.force_validate = False
            state.status, state.note = "waiting", f"iteration {state.iteration}: {' -> '.join(stages)}"
            queued += len(stages)
            n_submitted += len(stages)

        autotune_pnn.write_overview(states, overview_path)
        if any(state.status in ("ready", "waiting") for state in states):
            time.sleep(arguments.poll_seconds)

    autotune_pnn.write_overview(states, overview_path)
    counts = {status: sum(state.status == status for state in states) for status in ("passed", "failed", "stopped")}
    logger.info("done: %s, %d submissions. Overview: %s", counts, n_submitted, overview_path)


if __name__ == "__main__":
    main()
