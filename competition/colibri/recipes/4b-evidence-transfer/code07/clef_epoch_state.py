"""Bounded, recoverable checkpoint storage for the Colibri-4B epochs."""

import json
import random
import shutil
import tempfile
from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch


def file_hash(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def trainables(model):
    return {name: value for name, value in model.named_parameters() if value.requires_grad}


def capture_rng(device):
    np_state = np.random.get_state()
    return {
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "rng_python": random.getstate(),
        "rng_numpy": (np_state[0], np_state[1].tolist(), *np_state[2:]),
    }


class Checkpoints:
    """Write one slot while the last verified slot remains available in the bucket."""

    def __init__(self, folder, identity):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.identity = identity
        self.slot = None
        self.step = -1

    def restore(self, model, optimizer, device, rank=0):
        receipts = []
        markers = list(self.folder.glob("slot-*.json"))
        for marker in markers:
            try:
                doc = json.loads(marker.read_bytes())
            except (UnicodeError, json.JSONDecodeError):
                continue
            if doc["identity"] != self.identity:
                raise ValueError("Checkpoint belongs to a different run, recipe or corpus")
            slot = doc["slot"]
            if slot not in (0, 1) or marker.name != f"slot-{slot}.json":
                raise ValueError("Checkpoint slot mismatch")
            receipts.append(doc)
        for doc in sorted(receipts, key=lambda rec: rec["step"], reverse=True):
            payload = self.folder / f"slot-{doc['slot']}.pt"
            if not payload.exists() or payload.stat().st_size != doc["bytes"]:
                continue
            if file_hash(payload) != doc["sha256"]:
                continue
            state = torch.load(payload, map_location="cpu", weights_only=True)
            if state["identity"] != self.identity or state["cursor"]["step"] != doc["step"]:
                raise ValueError("Checkpoint cursor or identity mismatch")
            named = trainables(model)
            if named.keys() != state["parameters"].keys():
                raise ValueError("Trainable names differ from checkpoint")
            with torch.no_grad():
                for name, param in named.items():
                    value = state["parameters"][name]
                    if value.shape != param.shape or value.dtype != param.dtype:
                        raise ValueError(f"Checkpoint tensor mismatch at {name}")
                    param.copy_(value)
            optimizer.load_state_dict(state["optimizer"])
            rng = state["rank_rng"][rank] if "rank_rng" in state else state
            random.setstate(rng["rng_python"])
            np_state = rng["rng_numpy"]
            np.random.set_state((np_state[0], np.array(np_state[1], dtype=np.uint32), *np_state[2:]))
            torch.set_rng_state(rng["rng_torch"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(rng["rng_cuda"], device)
            self.slot, self.step = doc["slot"], doc["step"]
            return state["cursor"]
        if markers:
            raise ValueError("No intact committed checkpoint")
        return None

    def save(self, model, optimizer, device, cursor, rank_rng=None):
        if cursor["step"] <= self.step:
            raise ValueError("Checkpoint cursor did not advance")
        slot = 0 if self.slot is None else 1 - self.slot
        state = {
            "identity": self.identity,
            "cursor": cursor,
            "parameters": {n: p.detach().cpu() for n, p in trainables(model).items()},
            "optimizer": optimizer.state_dict(),
        }
        if rank_rng is None:
            state.update(capture_rng(device))
        else:
            state["rank_rng"] = rank_rng
        # Local serialization avoids short reads from seeks in an object-store mount.
        with tempfile.TemporaryDirectory() as scratch:
            local = Path(scratch) / "state.pt"
            torch.save(state, local)
            receipt = {
                "identity": self.identity,
                "slot": slot,
                "step": cursor["step"],
                "bytes": local.stat().st_size,
                "sha256": file_hash(local),
            }
            shutil.copyfile(local, self.folder / f"slot-{slot}.pt")
        (self.folder / f"slot-{slot}.json").write_text(json.dumps(receipt) + "\n")
        self.slot, self.step = slot, cursor["step"]
        return receipt
