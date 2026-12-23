# Environment setup for Polaris

The original benchmarks loaded `conda/2026-10-01` and activated `base`. Use that site environment for a direct comparison. A complete package export from the original runs is unavailable.

## Use the site environment

On a Polaris login node, open the Git checkout and run:

```bash
module use /soft/modulefiles
module load conda/2026-10-01
conda activate base
python environment/check.py
```

This checks that the benchmark packages import and that PyTorch was built for CUDA with NCCL. The PBS job checks the GPUs and BF16 support once it has an allocation. The two-node setup also requires the site MPI/PALS launcher and the AWS Libfabric NCCL plugin configured in the PBS script.

Set `conda_module` to `conda/2026-10-01` and `conda_env` to `base` in `cluster.local.json`. PBS loads both when the job starts. The repository runs directly from its checkout through `PYTHONPATH`. Point `siglip2_cache` at the shared cache with the pinned camera model so the job can load the model offline.

## Create a separate environment

If your team needs an environment it can maintain, clone the active site environment on Polaris. Choose a writable shared location that is visible from compute nodes.

```bash
benchmark_env=/path/to/shared/envs/geoproof-v2x-polaris
conda create --prefix "$benchmark_env" --clone base
conda activate "$benchmark_env"
python environment/check.py
```

Set `conda_env` in `cluster.local.json` to that absolute path and keep the same `conda_module`. Start with the cloned CUDA and PyTorch packages. If an import is missing, use the site-supported package and check the environment again before submitting. The file `requirements-ccast-training.txt` records camera-package pins from the CCAST setup.

## Record or export an environment

Every benchmark job writes `environment.json` alongside its logs. This check runs before training and contributes to PBS wall time. To capture the active environment separately, run:

```bash
python environment/check.py --all-packages > geoproof-environment.local.json
conda list --explicit > geoproof-conda-explicit.local.txt
```

The JSON file records Python package versions for comparison. The explicit Conda file records Conda package builds for the same platform. A colleague using that platform and the same package sources can recreate the Conda packages with `conda create --prefix /path/to/env --file geoproof-conda-explicit.local.txt`. Compare the recreated Python package inventory with the JSON record to identify any packages installed separately with pip. Keep the export in shared project storage and review channel URLs before sharing it.

Use the Polaris module or a clone of it for Polaris runs. On CCAST, use a supported local CUDA environment with the same model dependencies and verify it with the same checker. The supplied PBS and network settings are for Polaris.
