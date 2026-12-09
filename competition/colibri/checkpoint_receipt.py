"""Verify either a released 2B adapter or the original Halo training receipt."""
import hashlib
import json


def checkpoint_receipt(folder):
    release = folder / "release.json"
    if release.exists():
        info = json.loads(release.read_bytes())
        if (info["base_model"], info["base_revision"]) != ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"):
            raise ValueError("The six-task evaluator requires the frozen Qwen3.5-2B backbone")
        weights = info["weights"]
        if set(weights) != {"adapter_model.safetensors", "adapter_config.json"}:
            raise ValueError("Unexpected components in the released 2B adapter")
        recipe = "residual" if "colibri_head" in (json.loads((folder / "adapter_config.json").read_bytes()).get("modules_to_save") or []) else "lora"
    else:
        cursor = json.loads((folder / "cursor.json").read_bytes())
        weights = {"adapter_model.safetensors": cursor["adapter_sha256"]}
        recipe = cursor["recipe"]
    for name, expected in weights.items():
        with (folder / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Checkpoint checksum mismatch in {name}")
    return weights["adapter_model.safetensors"], recipe
