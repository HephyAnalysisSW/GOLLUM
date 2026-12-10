#!/usr/bin/env python
"""Validate (and optionally autotune) many PNN jobs from one driver process.

Per job, sequentially: ICP training (if the artifact is missing) -> PNN training (if not trained) -> validation
(loss curve + closure + summary.txt). By default the driver stops there and reports a verdict per job.
With --autotune, failing jobs enter the loop: an Opus advisor (headless `claude -p`) proposes a bounded config patch,
the patched job is retrained as <job>_it<N> and validated again, until converged / plateau / max iterations / advisor stop.
All Slurm submissions go through this driver, throttled by a global --max-running cap counted on all of the user's jobs.

Run from the repo root inside the GOLLUM conda env, e.g.:
    python user/ricardo/nnlo_reweighting/autotune_pnn.py configs/unbinned_v9_rate/unbinned_*_rate.yaml --match 'scales_nnlo$' --list
    python user/ricardo/nnlo_reweighting/autotune_pnn.py --jobs-file user/ricardo/nnlo_reweighting/v6_symlinked_pnn_jobs.txt --max-running 20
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
from dataclasses import dataclass, field

import yaml

sys.path.insert(0, ".")
import common.user as user

logger = logging.getLogger("autotune_pnn")

STAGE_SBATCH = "user/ricardo/nnlo_reweighting/pnn_stage.sbatch"
RUNNING_STATES = ("PENDING", "RUNNING", "REQUEUED", "RESIZING", "SUSPENDED", "CONFIGURING", "COMPLETING")

# hard ceilings: command-line values above these are refused, whatever the caller asks for
CEILING_MAX_RUNNING = 30
CEILING_MAX_ITERATIONS = 6
CEILING_MAX_SUBMISSIONS = 500
# lifetime submissions per base job (persisted): ICP + (training + validation) per iteration
PER_JOB_MAX_SUBMISSIONS = 1 + 2 * (CEILING_MAX_ITERATIONS + 1)

# stage -> (time limit, qos)
STAGE_RESOURCES = {"icp": ("00:15:00", "rapid"), "pnn": ("08:00:00", "short"), "validate": ("00:15:00", "rapid")}

# dotted knob -> (type, lower, upper) or (type, allowed values); only knobs that pnn_training.py really reads.
ALLOWED_KNOBS = {
    "model.hidden_layers": ("layers", 16, 512),
    "model.activation": ("choice", ("relu", "tanh", "swish", "elu", "gelu")),
    "optim.epochs": ("int", 50, 1000),
    "optim.phaseout_epochs": ("int", 0, 1000),
    "optim.learning_rate": ("float", 1e-5, 5e-3),
    "optim.weight_decay": ("float", 0.0, 1e-2),
    "optim.l1": ("float", 0.0, 1e-3),
    "optim.l2": ("float", 0.0, 1e-3),
    "early_stopping.patience": ("int", 5, 100),
    "early_stopping.min_delta": ("float", 0.0, 1e-2),
    "early_stopping.warmup_epochs": ("int", 0, 200),
}


@dataclass
class JobState:
    """Bookkeeping for one base PNN job across iterations."""
    config_path: str
    base_job_id: str
    raw_config: dict
    base_block: dict
    pnn_root: str
    summary_root: str
    history_dir: str
    history: list = field(default_factory=list)
    iteration: int = 0
    cumulative_patch: dict = field(default_factory=dict)
    status: str = "ready"  # ready | waiting | passed | failed | stopped
    slurm_ids: list = field(default_factory=list)
    note: str = ""
    metrics: dict | None = None
    force_validate: bool = False  # --revalidate: redo validation of iteration 0 even if summary.txt exists

    @property
    def current_job_id(self) -> str:
        return self.base_job_id if self.iteration == 0 else f"{self.base_job_id}_it{self.iteration}"

    @property
    def current_config(self) -> str:
        if self.iteration == 0:
            return self.config_path
        return os.path.splitext(self.config_path)[0] + f"_autotune_{self.current_job_id}.yaml"

    @property
    def summary_path(self) -> str:
        return os.path.join(self.summary_root, self.current_job_id, "summary.txt")

    @property
    def submissions_path(self) -> str:
        return os.path.join(self.history_dir, "submissions.txt")


def run_command(arguments: list[str], input_text: str | None = None, working_dir: str | None = None) -> str:
    """Run a command, return stdout, crash on non-zero exit."""
    return subprocess.run(arguments, input=input_text, capture_output=True, text=True, check=True, cwd=working_dir).stdout


def find_job(raw_config: dict, job_id: str) -> dict:
    """Return the job block with this id from the raw YAML dict."""
    return next(job for job in raw_config["jobs"] if job["id"] == job_id)


def select_jobs(arguments: argparse.Namespace) -> list[tuple[str, str]]:
    """(config, pnn job id) pairs from --jobs-file lines (<config> [region] <job>) or from configs filtered by --match."""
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
                     if job.get("type") == "pnn" and pattern.search(job["id"])]
    return selected


def make_state(config_path: str, job_id: str) -> JobState:
    """Load config + history of one base job."""
    with open(config_path) as config_file:
        raw_config = yaml.safe_load(config_file)
    base_block = find_job(raw_config, job_id)
    if base_block.get("type") != "pnn":
        raise ValueError(f"{job_id} in {config_path} is not a PNN job")
    version, region = raw_config["version"], base_block["region"]
    state = JobState(
        config_path=config_path, base_job_id=job_id, raw_config=raw_config, base_block=base_block,
        pnn_root=os.path.join(user.model_directory, version, region, "PNN"),
        summary_root=os.path.join(user.plot_directory, "PNN_training_closure", version, region),
        history_dir=os.path.join(user.output_directory, "autotune", job_id),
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
    """A PNN counts as trained if it finished (done) or has a best checkpoint (older artifacts have no done marker)."""
    return os.path.exists(os.path.join(model_dir, "done")) or os.path.exists(os.path.join(model_dir, "checkpoint"))


def planned_stages(state: JobState) -> list[str]:
    """Stages still needed for the current iteration, in dependency order."""
    stages = []
    icp_job_id = state.base_block.get("extras", {}).get("use_icp")
    if icp_job_id:
        icp_block = find_job(state.raw_config, icp_job_id)
        icp_file = os.path.join(os.path.dirname(state.pnn_root), "ICP", icp_block["output"]["filename"])
        if not os.path.exists(icp_file):
            stages.append("icp")
    if not is_trained(os.path.join(state.pnn_root, state.current_job_id)):
        stages.append("pnn")
    if "pnn" in stages or state.force_validate or not os.path.exists(state.summary_path):
        stages.append("validate")
    return stages


def read_submission_count(state: JobState) -> int:
    """Lifetime number of Slurm submissions for this base job."""
    if not os.path.exists(state.submissions_path):
        return 0
    with open(state.submissions_path) as count_file:
        return int(count_file.read().strip())


def submit_chain(state: JobState, stages: list[str], loss_prefix: str) -> list[str]:
    """Submit the stages as an afterok chain; returns the Slurm ids."""
    if state.iteration > 0 and not os.path.exists(state.current_config):
        write_iteration_config(state)
    os.makedirs(state.history_dir, exist_ok=True)
    slurm_ids = []
    for stage in stages:
        job_id = state.base_block["extras"]["use_icp"] if stage == "icp" else state.current_job_id
        config_path = state.config_path if stage == "icp" else state.current_config
        time_limit, qos = STAGE_RESOURCES[stage]
        environment = ["NONE"] + ([f"PNN_ROOT={state.pnn_root}", f"PREFIX={loss_prefix}"] if stage == "validate" else [])
        # --kill-on-invalid-dep: otherwise a failed upstream job leaves dependents PENDING forever
        command = ["sbatch", "--parsable", "--kill-on-invalid-dep=yes", f"--job-name={stage}_{job_id}"[:60],
                   f"--time={time_limit}", f"--qos={qos}", "--export=" + ",".join(environment)]
        if slurm_ids:
            command.append(f"--dependency=afterok:{slurm_ids[-1]}")
        command += [STAGE_SBATCH, stage, config_path, job_id]
        slurm_ids.append(run_command(command).strip().split(";")[0])
        new_count = read_submission_count(state) + 1  # read before open("w") truncates the file
        with open(state.submissions_path, "w") as count_file:
            count_file.write(str(new_count))
        logger.info("submitted %-8s %s -> %s", stage, job_id, slurm_ids[-1])
    return slurm_ids


def count_queued_jobs() -> int:
    """All of the user's queued + running Slurm jobs (array tasks expanded), not only the driver's."""
    output = run_command(["squeue", "-h", "-r", "-u", os.environ["USER"], "-o", "%i"])
    return len(output.split())


def poll_states(slurm_ids: list[str]) -> dict[str, str]:
    """One sacct call for all given job ids -> {id: state}; ids not yet known to sacct are missing."""
    if not slurm_ids:
        return {}
    output = run_command(["sacct", "-n", "-P", "-X", "-j", ",".join(slurm_ids), "-o", "JobID,State"])
    return dict(line.split("|", 1) for line in output.strip().splitlines() if line)


def parse_summary(summary_path: str) -> dict:
    """Parse summary.txt into loss stats and closure rows."""
    summary = {"loss": {}, "rows": []}
    row_pattern = re.compile(r"^(\(.*?\))\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)$")
    with open(summary_path) as summary_file:
        for line in summary_file:
            if line.startswith("n_epochs="):
                summary["loss"] = {key: float(value) for key, value in (item.split("=") for item in line.split())}
            match = row_pattern.match(line.strip())
            if match:
                base_point, feature, yield_ratio, chi2_ndf, max_pull, max_rel_dev = match.groups()
                summary["rows"].append({"base_point": base_point, "feature": feature, "yield_ratio": float(yield_ratio),
                                        "chi2_ndf": float(chi2_ndf), "max_pull": float(max_pull),
                                        "max_rel_dev": float(max_rel_dev)})
    if not summary["rows"]:
        raise RuntimeError(f"No closure rows parsed from {summary_path}")
    return summary


def closure_metrics(summary: dict) -> dict:
    """Worst-case closure numbers over all base points and features (NaN max_rel_dev rows ignored)."""
    rows = summary["rows"]
    worst_chi2 = max(rows, key=lambda row: row["chi2_ndf"])
    worst_pull = max(rows, key=lambda row: row["max_pull"])
    worst_yield = max(rows, key=lambda row: abs(row["yield_ratio"] - 1.0))
    finite_rel_dev = [row for row in rows if row["max_rel_dev"] == row["max_rel_dev"]]
    worst_rel_dev = max(finite_rel_dev, key=lambda row: row["max_rel_dev"]) if finite_rel_dev else None
    return {
        "worst_chi2_ndf": worst_chi2["chi2_ndf"], "worst_chi2_where": f"{worst_chi2['base_point']} {worst_chi2['feature']}",
        "worst_max_pull": worst_pull["max_pull"], "worst_pull_where": f"{worst_pull['base_point']} {worst_pull['feature']}",
        "worst_yield_dev": abs(worst_yield["yield_ratio"] - 1.0),
        "worst_rel_dev": worst_rel_dev["max_rel_dev"] if worst_rel_dev else float("nan"),
        "worst_rel_dev_where": f"{worst_rel_dev['base_point']} {worst_rel_dev['feature']}" if worst_rel_dev else "-",
    }


def is_converged(metrics: dict, arguments: argparse.Namespace) -> bool:
    """Success criterion on the worst-case closure numbers (placeholder until the relative non-closure metric)."""
    return (metrics["worst_chi2_ndf"] < arguments.max_chi2_ndf and metrics["worst_max_pull"] < arguments.max_pull
            and metrics["worst_yield_dev"] < arguments.max_yield_dev)


def validate_patch(patch: dict) -> dict:
    """Crash on any knob or value outside ALLOWED_KNOBS; return the patch unchanged."""
    for key, value in patch.items():
        if key not in ALLOWED_KNOBS:
            raise ValueError(f"Advisor proposed disallowed knob '{key}'")
        spec = ALLOWED_KNOBS[key]
        if spec[0] == "layers":
            ok = isinstance(value, list) and 1 <= len(value) <= 6 and all(isinstance(n, int) and spec[1] <= n <= spec[2] for n in value)
        elif spec[0] == "choice":
            ok = value in spec[1]
        elif spec[0] == "int":
            ok = isinstance(value, int) and spec[1] <= value <= spec[2]
        else:
            ok = isinstance(value, (int, float)) and spec[1] <= value <= spec[2]
        if not ok:
            raise ValueError(f"Advisor proposed out-of-range value for '{key}': {value}")
    return patch


def apply_patch(job_block: dict, patch: dict, default_early_stopping: dict) -> None:
    """Set dotted knobs on a job block in place; early_stopping starts from the full defaults block."""
    for key, value in patch.items():
        section, name = key.split(".")
        if section == "early_stopping" and "early_stopping" not in job_block:
            job_block["early_stopping"] = copy.deepcopy(default_early_stopping)
        job_block.setdefault(section, {})[name] = value


def patched_block(state: JobState) -> dict:
    """Base job block with the cumulative patch applied."""
    block = copy.deepcopy(state.base_block)
    apply_patch(block, state.cumulative_patch, state.raw_config.get("defaults", {}).get("early_stopping", {}))
    return block


def write_iteration_config(state: JobState) -> None:
    """Copy the config with the patched job appended; written next to the original so YAML includes still resolve."""
    new_job = patched_block(state)
    new_job["id"] = state.current_job_id
    if new_job["optim"]["phaseout_epochs"] > new_job["optim"]["epochs"]:
        raise ValueError(f"{state.current_job_id}: phaseout_epochs > epochs after patch {state.cumulative_patch}")
    raw_config = copy.deepcopy(state.raw_config)
    raw_config["jobs"].append(new_job)
    with open(state.current_config, "w") as new_file:
        yaml.safe_dump(raw_config, new_file, sort_keys=False)


def ask_advisor(state: JobState, arguments: argparse.Namespace) -> dict:
    """Ask Opus (headless Claude Code) for a bounded patch; returns {'diagnosis', 'action', 'patch'}."""
    with open(state.summary_path) as summary_file:
        summary_text = summary_file.read()
    job_block = patched_block(state)
    knob_text = json.dumps({key: list(spec[1:]) for key, spec in ALLOWED_KNOBS.items()}, indent=1)
    history_text = json.dumps([{key: entry[key] for key in ("iteration", "job_id", "patch", "metrics")} for entry in state.history], indent=1)
    prompt = f"""You are advising on training a parametric neural network (PNN) that learns per-event weight ratios
for systematic variations (parameters: {', '.join(job_block['parameters'])}) in dileptonic ttbar, on top of an
inclusive-yield parametrization (ICP) that already absorbs the total rate change. Closure compares the PNN prediction with the true
variation histograms per feature. Success: worst chi2_ndf < {arguments.max_chi2_ndf}, worst max_pull < {arguments.max_pull},
worst |yield_ratio-1| < {arguments.max_yield_dev}. Note: truth and prediction are built from the same events with different
weights, so chi2_ndf and max_pull (which use the truth stat. error) underestimate the significance; max_rel_dev is the most direct measure.
The learning rate is constant for (epochs - phaseout_epochs) epochs, then decays linearly to zero over phaseout_epochs
(phaseout_epochs must not exceed epochs). Early stopping acts on the validation loss. Optimizer is AdamW.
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
    state.metrics = closure_metrics(summary)
    converged = is_converged(state.metrics, arguments)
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


def write_overview(states: list[JobState], overview_path: str) -> None:
    """One line per base job: status, iteration, worst closure numbers, note."""
    lines = [f"# autotune overview, updated {time.strftime('%Y-%m-%d %H:%M:%S')}",
             f"{'base_job':<58}{'status':<9}{'iter':>5}{'chi2_ndf':>10}{'max_pull':>10}{'rel_dev':>9}  worst_rel_dev_where | note"]
    for state in states:
        metrics = state.metrics or {}
        lines.append(f"{state.base_job_id:<58}{state.status:<9}{state.iteration:>5}{metrics.get('worst_chi2_ndf', float('nan')):>10.3f}"
                     f"{metrics.get('worst_max_pull', float('nan')):>10.2f}{metrics.get('worst_rel_dev', float('nan')):>9.4f}"
                     f"  {metrics.get('worst_rel_dev_where', '-')} | {state.note}")
    with open(overview_path, "w") as overview_file:
        overview_file.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("configs", nargs="*", help="YAML configs to select PNN jobs from (with --match)")
    parser.add_argument("--match", default=None, help="Regex on PNN job ids (re.search)")
    parser.add_argument("--jobs-file", default=None, help="File with one '<config> [region] <pnn_job>' per line, instead of configs + --match")
    parser.add_argument("--list", action="store_true", help="Print the selected jobs and exit")
    parser.add_argument("--dry-run", action="store_true", help="Print planned stages / verdicts per job; no submission, no advisor")
    parser.add_argument("--revalidate", action="store_true", help="Redo the validation of iteration 0 even if summary.txt exists")
    parser.add_argument("--autotune", action="store_true", help="Enable advisor-driven retraining of failing jobs (default: validate only)")
    parser.add_argument("--max-running", type=int, default=20, help=f"Max queued+running Slurm jobs of the user (ceiling {CEILING_MAX_RUNNING})")
    parser.add_argument("--max-submissions", type=int, default=150, help=f"Max submissions in this run (ceiling {CEILING_MAX_SUBMISSIONS})")
    parser.add_argument("--max-iterations", type=int, default=4, help=f"Max advisor-driven retrainings per job (ceiling {CEILING_MAX_ITERATIONS})")
    parser.add_argument("--plateau-iterations", type=int, default=2, help="Stop a job if worst chi2_ndf did not improve for this many iterations")
    parser.add_argument("--max-chi2-ndf", type=float, default=1.5)
    parser.add_argument("--max-pull", type=float, default=3.0)
    parser.add_argument("--max-yield-dev", type=float, default=0.01)
    parser.add_argument("--loss-prefix", default="autotune", help="Sub-folder of www/PNN_losses for the loss plots")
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
        raise RuntimeError("No PNN jobs selected")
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
                logger.info("[dry-run] %-58s %s", state.base_job_id, state.note)
                continue
            stages = planned_stages(state)
            if stages:
                logger.info("[dry-run] %-58s would submit %s (iteration %d)", state.current_job_id, " -> ".join(stages), state.iteration)
            else:
                evaluate_only = argparse.Namespace(**{**vars(arguments), "autotune": False})
                evaluate(state, evaluate_only)
                logger.info("[dry-run] %-58s summary exists: %s (worst chi2_ndf %.3f, rel_dev %.4f at %s)", state.current_job_id,
                            state.status, state.metrics["worst_chi2_ndf"], state.metrics["worst_rel_dev"], state.metrics["worst_rel_dev_where"])
        return

    os.makedirs("user/ricardo/logs/autotune", exist_ok=True)
    overview_dir = os.path.join(user.output_directory, "autotune")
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
            state.slurm_ids = submit_chain(state, stages, arguments.loss_prefix)
            state.force_validate = False
            state.status, state.note = "waiting", f"iteration {state.iteration}: {' -> '.join(stages)}"
            queued += len(stages)
            n_submitted += len(stages)

        write_overview(states, overview_path)
        if any(state.status in ("ready", "waiting") for state in states):
            time.sleep(arguments.poll_seconds)

    write_overview(states, overview_path)
    counts = {status: sum(state.status == status for state in states) for status in ("passed", "failed", "stopped")}
    logger.info("done: %s, %d submissions. Overview: %s", counts, n_submitted, overview_path)


if __name__ == "__main__":
    main()
