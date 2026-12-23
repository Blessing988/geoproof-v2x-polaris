"""Validate and submit one GeoProof-V2X stress-test job on Polaris."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess


ROOT = Path(__file__).resolve().parent
ON = "ac-on-es-on"
OFF = "ac-off-es-off"
EXPERIMENTS = {
    **{f"scale-{gpus}": (gpus, 4, 8 // gpus, ON, "10pct") for gpus in (1, 2, 4, 8)},
    **{f"memory-{batch}": (1, batch, 24 // batch, OFF, "10pct") for batch in (1, 2, 4, 6, 8)},
    "settings-both-on": (1, 4, 6, ON, "10pct"),
    "settings-checkpointing-off": (1, 4, 6, "ac-off-es-on", "10pct"),
    "settings-segments-off": (1, 4, 6, "ac-on-es-off", "10pct"),
    "two-node-batch-2": (8, 2, 2, ON, "10pct"),
    "endurance-50pct": (8, 4, 1, ON, "50pct"),
}
SELECTIONS = {
    "10pct": {
        "validation.json": "10c9a246a5dcd4fae6123f8ccd1b9528522ec6fbc000aee1f519ceacb7ca3489",
        "manifest.json": "9b6e3dfa1ca8615ece76a31df2462c27b37501bbf3004a92f8d4a1ed37e71b2c",
        "selected_samples.jsonl": "d3c12112593851d492b9941556f611facaa9d648a79414f70b504b68aa137135",
    },
    "50pct": {
        "validation.json": "eb35b3f16f22727572e7872a89dd37c380d759a32c343088ed54bd033d67ab7d",
        "manifest.json": "d40b14d2fc6a9260c72db94f5e5d66357117f880527069a1786e0daf96af16d2",
        "selected_samples.jsonl": "4c20f0d060c123898d4e52fe62ac713fd6632cb168627e2ea43153b4b590175a",
    },
}


def check_selection(directory, pool):
    for name, expected in SELECTIONS[pool].items():
        path = directory / name
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"{path} differs from the archived {pool} selection.")


def setting(config, name):
    value = config[name]
    if not isinstance(value, str) or not value or re.search(r'[\s,=\\\x00]', value):
        raise ValueError(f"Use a nonempty value without whitespace, commas or equals signs for {name}.")
    return value


def directory(config, name):
    path = Path(setting(config, name)).expanduser()
    if not path.is_absolute() or not path.is_dir():
        raise ValueError(f"{name} must name an existing absolute directory: {path}")
    return path.resolve()


def build_command(experiment, config, commit, dataset_percent=None):
    gpus, batch, accumulation, memory, default_pool = EXPERIMENTS[experiment]
    pool = default_pool if dataset_percent is None else f"{dataset_percent}pct"
    if experiment == "endurance-50pct" and pool != "50pct":
        raise ValueError("Use scale-8 for the 10% comparison.")
    if pool == "50pct" and (gpus, batch, accumulation, memory) != (8, 4, 1, ON):
        raise ValueError("The verified 50% setup uses scale-8 with both memory settings on.")
    nodes = 2 if gpus == 8 else 1
    queue = config.get("queue", "preemptable")
    if queue not in ("capacity", "preemptable"):
        raise ValueError("queue must be capacity or preemptable.")
    walltime = config.get("walltime", "12:00:00")
    if not isinstance(walltime, str) or not re.fullmatch(r"[0-9]+:[0-5][0-9]:[0-5][0-9]", walltime):
        raise ValueError("walltime must use HH:MM:SS.")
    paths = {
        "GEOPROOF_CODE_ROOT": ROOT,
        "GEOPROOF_DATASET_ROOT": directory(config, "dataset_root"),
        "GEOPROOF_REFERENCE_ROOT": directory(config, "reference_root"),
        "GEOPROOF_SELECTION_ROOT": directory(config, f"selection_{pool}"),
        "GEOPROOF_SIGLIP2_CACHE": directory(config, "siglip2_cache"),
        "GEOPROOF_OUTPUT_ROOT": directory(config, "output_root"),
    }
    check_selection(paths["GEOPROOF_SELECTION_ROOT"], pool)
    env = {
        **{name: path.as_posix() for name, path in paths.items()},
        "GEOPROOF_EXPECTED_COMMIT": commit,
        "GEOPROOF_GEOMETRY_ID": f"w{gpus}-b{batch}-ga{accumulation}",
        "GEOPROOF_WORLD_SIZE": str(gpus),
        "GEOPROOF_MICROBATCH_SIZE": str(batch),
        "GEOPROOF_GRADIENT_ACCUMULATION": str(accumulation),
        "GEOPROOF_PBS_QUEUE": queue,
        "GEOPROOF_MEMORY_PROFILE_ID": memory,
        "GEOPROOF_POOL": pool,
        "GEOPROOF_CONDA_MODULE": config.get("conda_module", "conda/2026-10-01"),
        "GEOPROOF_CONDA_ENV": config.get("conda_env", "base"),
    }
    variables = ",".join(f"{name}={setting(env, name)}" for name in env)
    launcher = ROOT / "jobs/polaris/m2fa_10pct_all8_segment.pbs"
    return ["qsub", "-A", setting(config, "account"), "-q", queue, "-N",
            f"GP{pool[:-3]}_{gpus}G{batch}B", "-l", f"select={nodes}:ncpus=32", "-l",
            "place=scatter", "-l", f"walltime={walltime}", "-l",
            f"filesystems={setting(config, 'filesystems')}", "-v", variables, str(launcher)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", nargs="?", choices=EXPERIMENTS)
    parser.add_argument("--list", action="store_true", help="Show the available tests.")
    parser.add_argument("--config", type=Path, help="Path to a local cluster configuration.")
    parser.add_argument("--dataset-percent", type=int, choices=(10, 50),
                        help="Choose the verified training pool. Defaults to the experiment preset.")
    parser.add_argument("--submit", action="store_true", help="Submit after validation.")
    args = parser.parse_args()
    if args.list:
        for name, (gpus, batch, accumulation, memory, pool) in EXPERIMENTS.items():
            print(f"{name:29} {gpus} GPU(s)  {batch}/GPU  accumulation {accumulation}  "
                  f"global {gpus * batch * accumulation}  {memory}  {pool}")
        return
    if args.experiment is None or args.config is None:
        parser.error("provide an experiment and --config, or use --list")
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("The cluster configuration must be a JSON object.")
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        subprocess.run(["git", "diff-index", "--quiet", "HEAD", "--"], cwd=ROOT, check=True)
        command = build_command(args.experiment, config, commit, args.dataset_percent)
        print(shlex.join(command), flush=True)
        if args.submit:
            subprocess.run(command, check=True)
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"Benchmark preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
