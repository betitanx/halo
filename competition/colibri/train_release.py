"""Reproduce the primary final stage on one RTX PRO 6000 in the Halo Blackwell 1.3.0 image."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from huggingface_hub import snapshot_download

HERE = Path(__file__).resolve().parent
DATA = "betitanx/colibri-decision-training"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Writable checkpoint directory")
    parser.add_argument("--prepare-only", action="store_true", help="Verify inputs and parent without training")
    args = parser.parse_args()
    revision = json.loads((HERE / "artifacts/training-release.json").read_text())["dataset_revision"]
    stage = Path(snapshot_download(DATA, repo_type="dataset", revision=revision,
                                   allow_patterns=["inference/2b/*"])) / "inference/2b"
    epoch = json.loads((stage / "train.json").read_bytes())
    expected_pool = "d4bb233fa69ac36665b21fa26f296add11e5c67c437ccbc358215156bf746d53"
    if epoch["rows"] != 38000 or epoch["pool_sha256"] != expected_pool:
        raise ValueError("Unexpected epoch")
    for path, expected in [(stage / "train.parquet", epoch["encoded_file_sha256"]),
                           *((stage / "parent" / name, value) for name, value in epoch["parent_files"].items())]:
        if digest(path) != expected:
            raise ValueError(f"Input mismatch: {path.name}")
    print("Verified 38,000 training rows, encoded file and parent weights.", flush=True)
    if args.prepare_only:
        return
    code = HERE / "recipes/2b-inference/code03"
    env = dict(os.environ, INPUT=str(stage), STATE=str(args.output.resolve()), POOL_SHA=expected_pool,
               TRAIN_SECONDS="1970", COLIBRI_INPUT_STEM="train", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1",
                    "--", "train.py"], cwd=code, env=env, check=True)


if __name__ == "__main__":
    main()
