# GeoProof-V2X Polaris stress tests

This repository runs the GeoProof-V2X training stress tests on Polaris. The tests measure training time, GPU utilization, memory use, and the batch sizes that fit. Each launch runs the first 20 model updates of its selected schedule.

## Cluster inputs

Use a Polaris allocation with the NVIDIA A100 environment. The default module is `conda/2026-10-01`, the module recorded for the original runs. The two-node tests use the original Polaris MPI/PALS and NCCL setup. Run the commands from a clean Git checkout on a filesystem that the compute nodes can read.

## Set up and verify the environment

From the repository on a Polaris login node, load the same environment used for the original runs:

```bash
module use /soft/modulefiles
module load conda/2026-10-01
conda activate base
python environment/check.py
```

The checker verifies the training imports and PyTorch's CUDA and NCCL support. PBS activates the environment again at job start and checks GPU visibility and BF16 support on the first allocated node. Keep `conda_module` and `conda_env` in `cluster.local.json` set to the environment you verified.

To create a team-managed copy and record its package versions:

```bash
benchmark_env=/path/to/shared/envs/geoproof-v2x-polaris
conda create --prefix "$benchmark_env" --clone base
conda activate "$benchmark_env"
python environment/check.py --all-packages > geoproof-environment.local.json
conda list --explicit > geoproof-conda-explicit.local.txt
```

Use a writable directory visible from the compute nodes. Set `conda_env` to the cloned environment's absolute path. The JSON records Python package versions and the Conda export records package builds. [Environment setup details](environment/README.md)

## Data and model files

The cluster configuration points to these assets:

| Setting | What to provide |
| --- | --- |
| `dataset_root` | A readable dataset directory with the original benchmark directory layout and all files referenced by the selection. |
| `selection_10pct` | The original 10% selection directory, called `derived-10pct-v1` in the benchmark staging area. |
| `selection_50pct` | The original 50% selection directory, called `transfer` in the benchmark staging area. |
| `reference_root` | The pinned benchmark reference directory containing the expected TUMTraf devkit assets. The job validates the assets before training. |
| `siglip2_cache` | The shared Hugging Face cache containing the pinned SigLIP2 camera encoder. The training job loads from this cache. |
| `output_root` | A writable shared directory for logs and checkpoints from all allocated nodes. |

For each selection, provide the original `validation.json`, `manifest.json`, and `selected_samples.jsonl` files. The launcher checks all three against the recorded checksums before submission. The 10% and 50% pools contain 16,942 and 84,739 training samples, respectively, covering all eight dataset families. Access to the full dataset supplies the raw files for these tests. The selection files still determine which samples the tests use. If the full dataset is organized differently, use the verified benchmark staging layout or map the dataset directories to that layout on shared storage.

The data, selection manifests, reference assets, model weights, and run outputs are supplied through cluster storage. Grant the administrators read access to the shared inputs and use a separate output directory writable by their jobs.

## Run a test

Copy `cluster.example.json` to `cluster.local.json` and fill in the allocation and paths. Choose a queue and wall time that fit the allocation. The original 20-update runs took hours, including over eight hours on one GPU in the scaling comparison.

```bash
cp cluster.example.json cluster.local.json
python benchmark.py --list
python benchmark.py scale-1 --dataset-percent 10 --config cluster.local.json
python benchmark.py scale-1 --dataset-percent 10 --config cluster.local.json --submit
```

The third command checks the input paths, selection files, and Git checkout and prints the PBS command. The fourth submits one job. Use the same configuration to run other cases by changing the experiment name. Run `scale-1` first to check the environment, then choose the remaining tests for the allocation.

`--dataset-percent` controls the pool available to the job. Use `--dataset-percent 50` with `scale-8` for the verified larger-pool setup. The preset `endurance-50pct` selects the same setup. A 100% pool would contain all 169,349 eligible training samples across all eight dataset families. This release supports the archived 10% and 50% pools. A full-pool run requires a separately validated full selection and schedule. A single launch runs 20 updates, so a larger pool changes the samples available to that launch. Traversing the entire pool requires additional updates.

| Comparison | Experiment names | Setup |
| --- | --- | --- |
| GPU scaling | `scale-1`, `scale-2`, `scale-4`, `scale-8` | Four samples at a time per GPU and 32 samples per model update. Eight GPUs use two nodes. Both memory settings are on. |
| One-GPU memory capacity | `memory-1`, `memory-2`, `memory-4`, `memory-6`, `memory-8` | One, two, four, six, or eight samples at a time, with a global batch of 24. Both memory settings are off. |
| Effect of the memory settings | `settings-both-on`, `settings-checkpointing-off`, `settings-segments-off`, `memory-4` | One GPU, four samples at a time, and a global batch of 24. The settings are activation checkpointing and expandable CUDA memory segments. |
| Two-node test with two samples per GPU | `two-node-batch-2` | Eight GPUs, two samples at a time per GPU, and a global batch of 32. |
| Larger training pool | `endurance-50pct` | Eight GPUs and a global batch of 32. Runs the first 20 updates of the original 100-update schedule. |

## Read the results

Under `output_root`, the launcher creates a directory for the pool, GPU configuration, PBS job ID, and attempt number. Inspect `attempt.json` for job settings, `job.log` for training output, and `terminal-receipt.json` for the result. A completed 20-update run records `segment_pass`. A detected CUDA out-of-memory limit records `memory_limit` and can have a successful PBS exit code. For an interrupted job, check the PBS accounting record and any remaining per-process logs. Scheduler termination can leave the job without a terminal receipt.

GPU CSV logs report utilization, memory, power, temperature, and clock readings. Per-process JSONL logs report training timing. The `environment.json` record reports the Python packages, CUDA build, NCCL version, and GPUs visible on the first allocated node. Checkpoint manifests and payloads are written under the shared output directory.

## Version and checks

The source export uses the final Polaris revision `3c03e2d`. Its 10% runner contains the earlier scaling implementation from `157da87` and the six-sample memory configuration added in `e717e92`. The portable PBS launcher takes paths and the software environment from the local configuration. Run receipts record the commit of the shared checkout.

Use the same Polaris software build, hardware, selection files, and model cache when comparing with the original timings. Running the same workload on CCAST requires a scheduler launcher and environment appropriate to that cluster.

```bash
python -m pytest -q tests/test_polaris_m2fa_10pct.py tests/test_derive_polaris_fraction_selection.py
bash -n jobs/polaris/m2fa_10pct_all8_segment.pbs
bash -n jobs/polaris/m2fa_10pct_rank_launcher.sh
```
