"""Check the training environment and print a version record as JSON."""

import argparse
import importlib
from importlib import metadata
import json
import os
import platform
import sys


IMPORTS = {
    "numpy": "numpy",
    "Pillow": "PIL.Image",
    "pydantic": "pydantic",
    "PyYAML": "yaml",
    "torch": "torch",
    "transformers": "transformers",
    "huggingface-hub": "huggingface_hub",
    "safetensors": "safetensors.torch",
}


def inspect_environment(expected_gpus, include_packages):
    record = {
        "python": platform.python_version(),
        "platform": platform.system(),
        "machine": platform.machine(),
        "conda_module": os.environ.get("GEOPROOF_CONDA_MODULE"),
        "conda_environment": os.environ.get("CONDA_DEFAULT_ENV"),
        "packages": {},
        "expected_gpus": expected_gpus,
    }
    errors = []
    modules = {}
    if sys.version_info < (3, 11):
        errors.append("Use Python 3.11 or newer.")
    for name, module in IMPORTS.items():
        try:
            record["packages"][name] = metadata.version(name)
            modules[name] = importlib.import_module(module)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            errors.append(f"{name}: {error}")

    transformers = modules.get("transformers")
    if transformers is not None:
        try:
            getattr(transformers, "SiglipVisionModel")
        except (AttributeError, ImportError, OSError, RuntimeError, ValueError) as error:
            errors.append(f"SigLIP vision model import: {error}")

    torch = modules.get("torch")
    if torch is not None:
        record["torch_cuda_build"] = torch.version.cuda
        record["nccl_available"] = torch.distributed.is_nccl_available()
        if torch.version.cuda is None or not record["nccl_available"]:
            errors.append("Use the site-supported CUDA build of PyTorch with NCCL.")
        if expected_gpus is not None:
            count = torch.cuda.device_count()
            record["visible_gpus"] = count
            if count != expected_gpus or not torch.cuda.is_available():
                errors.append(f"Expected {expected_gpus} working GPU(s) on this node, found {count}.")
            else:
                record["gpu_models"] = [torch.cuda.get_device_name(i) for i in range(count)]
                record["bf16_supported"] = torch.cuda.is_bf16_supported()
                if not record["bf16_supported"]:
                    errors.append("The selected GPUs must support BF16 training.")
                if record["nccl_available"]:
                    record["nccl_version"] = torch.cuda.nccl.version()

    if include_packages:
        record["installed_python_packages"] = sorted(
            f"{distribution.metadata['Name']}=={distribution.version}"
            for distribution in metadata.distributions()
            if distribution.metadata.get("Name")
        )
    record["errors"] = errors
    record["status"] = "failed" if errors else "ok"
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-gpus", type=int, help="Check this many GPUs on the current node.")
    parser.add_argument("--all-packages", action="store_true", help="Include the full Python package inventory.")
    args = parser.parse_args()
    if args.expect_gpus is not None and args.expect_gpus < 1:
        parser.error("--expect-gpus must be positive")
    record = inspect_environment(args.expect_gpus, args.all_packages)
    print(json.dumps(record, indent=2, sort_keys=True))
    return int(bool(record["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
