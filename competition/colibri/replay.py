"""Reproduce the six-task metric on a Halo image using only public source downloads."""
import argparse
from checkpoint_receipt import checkpoint_receipt
import json
from pathlib import Path
import subprocess
import sys

from huggingface_hub import hf_hub_download, snapshot_download

HERE = Path(__file__).resolve().parent
BASE = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"


def run(script, *args):
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)], check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workdir", required=True, type=Path)
    choices = p.add_mutually_exclusive_group()
    choices.add_argument("--adapter", type=Path)
    choices.add_argument("--hf-adapter", "--model", dest="hf_adapter", help="Base model ID or the released adapter Hub ID")
    p.add_argument("--revision", help="Immutable Hub commit of the released adapter")
    p.add_argument("--split", choices=["dev", "reserve"], default="dev")
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    if a.hf_adapter and Path(a.hf_adapter).is_dir():
        a.adapter = Path(a.hf_adapter)
        a.hf_adapter = None
        digest, _ = checkpoint_receipt(a.adapter)
        if a.revision and a.revision != digest:
            p.error("For a local adapter, the revision must be its weight SHA-256")
    if a.hf_adapter == BASE:
        if a.revision and a.revision != REVISION:
            p.error("Base model revision differs from the frozen research revision")
        a.hf_adapter = None
    if a.hf_adapter and (not a.revision or len(a.revision) != 40 or any(c not in "0123456789abcdef" for c in a.revision)):
        p.error("Pass the exact 40-character Hub revision for the released adapter")
    workspace = a.workdir.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    panel = workspace / "panel.jsonl"
    run("rebuild_panel.py", "--cache", workspace / "sources", "--out", panel)
    if not a.prepare_only and a.split == "reserve":
        assigned = json.loads((HERE / "panel-splits.json").read_bytes())
        subset = workspace / f"panel-{a.split}.jsonl"
        with panel.open() as source, subset.open("w") as destination:
            for line in source:
                if assigned[json.loads(line)["_evaluation"]["run_id"]] in {"cal", a.split}:
                    destination.write(line)
        panel = subset
    tokenizer = hf_hub_download(BASE, "tokenizer.json", revision=REVISION)
    tasks = workspace / ("packed-reserve" if not a.prepare_only and a.split == "reserve" else "packed")
    run("pack_inputs.py", "--cases", panel, "--tokenizer", tokenizer, "--out", tasks, "--name", "panel")
    if a.prepare_only:
        return
    adapter = a.adapter
    if a.hf_adapter:
        adapter = Path(snapshot_download(a.hf_adapter, revision=a.revision,
                       allow_patterns=["adapter_model.safetensors", "adapter_config.json", "release.json", "cursor.json"]))
    extra = []
    model_id = REVISION
    if adapter is not None:
        adapter = adapter.resolve()
        model_id, _ = checkpoint_receipt(adapter)
        extra = ["--checkpoint", adapter]
    results = workspace / (("result-reserve-" if a.split == "reserve" else "result-") + model_id)
    if a.seed != 3407:
        results = results.with_name(f"{results.name}-seed-{a.seed}")
    run("evaluate.py", "--inputs", tasks / "panel.parquet", "--out", results, "--seed", a.seed, *extra)
    output = results / (a.split + ".json")
    run("score_panel.py", "--panel", panel, "--mapping", tasks / "panel-map.jsonl.gz", "--splits", HERE / "panel-splits.json",
        "--result", results, "--out", output, *(["--reserve"] if a.split == "reserve" else []))
    print("RESULT", output, "macro_task_accuracy", json.loads(output.read_text())["macro_task_accuracy"])


if __name__ == "__main__":
    main()
