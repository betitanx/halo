"""One ordered pass over the qualified 4B Parquet epoch, including its last partial update."""

import json
import math
import sys
import time
from hashlib import sha256

import pyarrow.compute as pc


def rate_factor(update, total, warmup):
    if not 1 <= update <= total or not 0 < warmup < total:
        raise ValueError("Invalid schedule bounds")
    if update <= warmup:
        return update / warmup
    return (1 + math.cos(math.pi * (update - warmup) / (total - warmup))) / 2


def verified_order(reader, cursor, batch):
    """Rebuild the prefix digest and token counters independently at the resume boundary."""
    count = cursor["rows"]
    if not 0 <= cursor["step"] <= math.ceil(reader.offsets[-1] / batch) or count != min(
        cursor["step"] * batch, reader.offsets[-1]
    ):
        raise ValueError("Saved optimizer step disagrees with next row")
    digest = sha256()
    remaining, reference, native = count, 0, 0
    for group in range(reader.file.num_row_groups):
        if not remaining:
            break
        part = reader.file.read_row_group(group, columns=["id", "reference_tokens", "input_ids"])
        part = part.slice(0, remaining)
        for item in part["id"].to_pylist():
            digest.update((item + "\n").encode())
        reference += pc.sum(part["reference_tokens"]).as_py()
        native += pc.sum(pc.list_value_length(part["input_ids"])).as_py()
        remaining -= part.num_rows
    if (remaining, reference, native, digest.hexdigest()) != (
        0,
        cursor["tokens"],
        cursor["native_tokens"],
        cursor["order_sha256"],
    ):
        raise ValueError("Saved cursor disagrees with the encoded epoch")
    return digest


def train_pass(
    reader,
    epoch,
    cursor,
    step_window,
    save,
    batch=64,
    warmup=694,
    save_interval=300,
    max_updates=None,
    schedule_updates=None,
    checkpoint_due=None,
):
    total = math.ceil(epoch["rows"] / batch)
    schedule_updates = total if schedule_updates is None else schedule_updates
    if schedule_updates < total:
        raise ValueError("Schedule ends before this epoch")
    if reader.offsets[-1] != epoch["rows"] or save_interval <= 0:
        raise ValueError("Invalid epoch or checkpoint interval")
    if max_updates is not None and max_updates < 1:
        raise ValueError("Expected at least one update")
    if cursor is None:
        cursor = {
            "step": 0,
            "rows": 0,
            "tokens": 0,
            "native_tokens": 0,
            "order_sha256": sha256().hexdigest(),
            "trace": [],
            "samples": [],
        }
    digest = verified_order(reader, cursor, batch)
    start_step = cursor["step"]
    next_save = time.monotonic() + save_interval
    due = checkpoint_due or (lambda deadline: time.monotonic() >= deadline)
    while cursor["step"] < total:
        start = cursor["rows"]
        stop = min(start + batch, epoch["rows"])
        rows = reader.read(start, stop)
        update = cursor["step"] + 1
        if len(rows) != stop - start:
            raise ValueError("Incomplete global update")
        loss = step_window(rows, rate_factor(update, schedule_updates, warmup))
        if not math.isfinite(loss):
            raise ValueError(f"Nonfinite training loss at update {update}")
        for row in rows:
            digest.update((row["id"] + "\n").encode())
        cursor.update(step=update, rows=stop, order_sha256=digest.hexdigest())
        cursor["tokens"] += sum(row["reference_tokens"] for row in rows)
        cursor["native_tokens"] += sum(len(row["input_ids"]) for row in rows)
        done = update == total
        limited = max_updates is not None and update - start_step == max_updates
        if done and (cursor["tokens"], cursor["native_tokens"], cursor["order_sha256"]) != (
            epoch["reference_tokens"],
            epoch["native_input_tokens"],
            epoch["ordered_ids_sha256"],
        ):
            raise ValueError("Final token counts or decision order disagree with manifest")
        if done or limited or due(next_save):
            cursor["trace"].append([update, loss])
            cursor["samples"].append([update, time.time(), cursor["tokens"]])
            save(cursor)
            sys.stdout.write(json.dumps({"checkpoint_step": update, "rows": stop, "loss": loss}) + "\n")
            sys.stdout.flush()
            next_save = time.monotonic() + save_interval
        if limited:
            break
    return cursor
