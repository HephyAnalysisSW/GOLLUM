"""Write a CBE.next Slurm job array that runs RunImpactPlots.py step1 once per nuisance."""
import os
import shlex
import sys

gollum_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
conda_env = "/groups/hephy/cms/robert.schoefbeck/conda/envs/hephy-ml-gpu-2"


def get_base_command() -> str:
    """Return the current command line, without --prepareSlurmJobs, shell-quoted."""
    argv = [a for a in sys.argv if a != "--prepareSlurmJobs"]
    return " ".join(shlex.quote(a) for a in argv)


def prepare_slurm_jobs(nuisance_names: list[str], base_cmd: str, base: str, version: str) -> str:
    """Write nuisance_list.txt and submit_impacts.slurm (one array task per nuisance); return the script path."""
    outdir = os.path.join(gollum_dir, "slurm", base, version)
    # Slurm opens the --output/--error files before the script runs, so logs/ must exist at submission.
    os.makedirs(os.path.join(outdir, "logs"), exist_ok=True)

    nuisance_list = os.path.join(outdir, "nuisance_list.txt")
    with open(nuisance_list, "w") as f:
        f.write("\n".join(nuisance_names) + "\n")

    slurm_script = os.path.join(outdir, "submit_impacts.slurm")
    with open(slurm_script, "w") as f:
        f.write(f"""#!/bin/bash
#SBATCH --job-name=impacts-{base}
#SBATCH --partition=c
#SBATCH --qos=rapid
#SBATCH --time=01:00:00
#SBATCH --array=0-{len(nuisance_names) - 1}
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --output={outdir}/logs/%x-%A_%a.out
#SBATCH --error={outdir}/logs/%x-%A_%a.err

eval "$(conda shell.bash hook)"
conda activate {conda_env}
set -euo pipefail
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

NUISANCE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" {nuisance_list})
echo "Array task $SLURM_ARRAY_TASK_ID: nuisance $NUISANCE"

cd {shlex.quote(os.getcwd())}
srun python {base_cmd} --nuisanceForImpacts "$NUISANCE"
""")

    print(f"Prepared {len(nuisance_names)} array tasks in {outdir}")
    print(f"Submit with:\n  sbatch {slurm_script}")
    return slurm_script
