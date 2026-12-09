"""Verify the official 4B training input against the released reference decisions."""

import argparse
import json
from functools import lru_cache
from hashlib import file_digest, sha256
from pathlib import Path
from string import ascii_uppercase

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=26)
def option_ids(width):
    if not 2 <= width <= 26:
        raise ValueError("Choice count outside the Colibri training schema")
    return list(ascii_uppercase[:width])


def verify(dataset):
    reference = dataset / "pool.parquet"
    encoded = dataset / "clef" / "train.parquet"
    pool = json.loads((dataset / "manifest.json").read_bytes())
    epoch = json.loads((encoded.parent / "epoch.json").read_bytes())
    pool_hash, native_hash = checksum(reference), checksum(encoded)
    if pool_hash != pool["sha256"] or pool_hash != epoch["pool_sha256"] or native_hash != epoch["encoded_file_sha256"]:
        raise ValueError("The training payload differs from its manifest")
    left = pq.ParquetFile(reference).iter_batches(
        batch_size=2048, columns=["id", "reference_tokens", "gold_option", "candidate_token_ids"]
    )
    right = pq.ParquetFile(encoded).iter_batches(
        batch_size=2048, columns=["id", "reference_tokens", "gold_option", "option_ids", "input_ids"]
    )
    rows = ref_tokens = native_tokens = 0
    order = sha256()
    for source, native in zip(left, right, strict=True):
        if not source.column("id").equals(native.column("id")):
            raise ValueError(f"Decision identity or order differs around row {rows}")
        for col in ("reference_tokens", "gold_option"):
            if not pc.cast(source.column(col), pa.int64()).equals(pc.cast(native.column(col), pa.int64())):
                raise ValueError(f"{col} differs around row {rows}")
        widths = pc.list_value_length(source.column("candidate_token_ids")).to_pylist()
        menus = native.column("option_ids").to_pylist()
        for w, menu, gold in zip(widths, menus, native.column("gold_option").to_pylist(), strict=True):
            if menu != option_ids(w) or not 0 <= gold < w:
                raise ValueError(f"Option order or target differs around row {rows}")
        for uid in native.column("id").to_pylist():
            order.update((uid + "\n").encode())
        ref_tokens += int(pc.sum(native.column("reference_tokens")).as_py())
        native_tokens += int(pc.sum(pc.list_value_length(native.column("input_ids"))).as_py())
        rows += native.num_rows
    observed = {"rows": rows, "ordered_ids_sha256": order.hexdigest(), "reference_tokens": ref_tokens}
    if any(observed[key] != manifest[key] for manifest in (pool, epoch) for key in observed):
        raise ValueError("Corpus totals or ordered ID digest differ")
    if native_tokens != epoch["native_input_tokens"]:
        raise ValueError("Native token count differs")
    return {**observed, "native_input_tokens": native_tokens, "pool_sha256": pool_hash,
            "encoded_file_sha256": native_hash, "option_orders_and_gold_indices_verified": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    print(json.dumps(verify(parser.parse_args().dataset), indent=2))
