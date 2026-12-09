"""Rebuild and verify the single Colibri epoch from its audited Parquet parent."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


OUT = Path(__file__).resolve().parents[1] / "outputs"
PARENT = OUT / "colibri-pool-226m.parquet"
TARGET = OUT / "colibri-pool-222m.parquet"
ROWS, TOKENS = 888_200, 222_225_241
ORDER = "b0d3e1fc05a0ffc46680157b545196d77aebb14a450493239f3231b603d804e3"
PARENT_SHA = "c8211c94235f7a9db3fc473e464774207642a44b245e6f2a27788533eb8cb0d7"


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for piece in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(piece)
    return h.hexdigest()


def order_window(window):
    lengths = window["reference_tokens"].to_pylist()
    return window.take(pa.array(sorted(range(len(window)), key=lengths.__getitem__)))


def build(path):
    parent = pq.ParquetFile(PARENT)
    meta = dict(parent.schema_arrow.metadata)
    meta.update({b"epoch_rows": str(ROWS).encode(), b"ordered_ids_sha256": ORDER.encode()})
    schema = parent.schema_arrow.with_metadata(meta)
    rest = schema.empty_table()
    with pq.ParquetWriter(path, schema, compression="zstd", compression_level=5) as writer:
        for batch in parent.iter_batches(batch_size=8192):
            table = pa.Table.from_batches([batch], schema=schema)
            table = table.filter(pc.not_equal(table["source"], "graphsyn"))
            table = pa.concat_tables([rest, table])
            cut = (len(table) // 2048) * 2048
            for i in range(0, cut, 2048):
                writer.write_table(order_window(table.slice(i, 2048)))
            rest = table.slice(cut)
        if len(rest) != 1416:
            raise ValueError(f"Unexpected final window of {len(rest)}")
        writer.write_table(order_window(rest))


def verify(path):
    positions = total = count = 0
    seen = set()
    ids = sha256()
    source_rows, source_tokens = Counter(), Counter()
    ref = {}
    q = pq.ParquetFile(path)
    for i in range(q.num_row_groups):
        t = q.read_row_group(i)
        lengths = t["reference_tokens"].to_pylist()
        if lengths != sorted(lengths) or len(lengths) % 8:
            raise ValueError(f"Invalid length bucket {i}")
        inp = pc.list_value_length(t["input_ids"])
        if pc.any(pc.not_equal(inp, pc.subtract(t["reference_tokens"], 1))).as_py():
            raise ValueError(f"Input token mismatch in window {i}")
        if (pc.min(t["gold_option"]).as_py() < 0 or
                pc.any(pc.greater_equal(t["gold_option"], pc.list_value_length(t["candidate_token_ids"]))).as_py()):
            raise ValueError(f"Gold outside candidate list in window {i}")
        positions += 2 * sum(n - 1 for n in lengths[1::2])
        for row_id, source, license_id, rev, n in zip(
            *(t[k].to_pylist() for k in ("id", "source", "license", "source_revision")), lengths, strict=True
        ):
            if row_id in seen or not license_id or not rev:
                raise ValueError(f"Duplicate or missing provenance for {row_id}")
            seen.add(row_id)
            ids.update((row_id + "\n").encode())
            source_rows[source] += 1
            source_tokens[source] += n
            ref.setdefault(source, set()).add((license_id, rev))
        count += len(t)
        total += sum(lengths)
    if (count, total, ids.hexdigest(), positions) != (ROWS, TOKENS, ORDER, 222_042_958):
        raise ValueError((count, total, ids.hexdigest(), positions))
    if len(ref) != 11 or "graphsyn" in ref:
        raise ValueError(sorted(ref))
    return {"file": TARGET.name, "sha256": digest(path), "parent_sha256": PARENT_SHA,
            "ordered_ids_sha256": ORDER, "rows": count, "reference_tokens": total, "input_tokens": total-count,
            "padded_input_positions_microbatch2": positions, "updates": count//8, "warmup_steps": 4441,
            "order": "exclude graphsyn, stable ascending reference_tokens in successive windows of 2048",
            "sources": {s: {"rows": source_rows[s], "reference_tokens": source_tokens[s],
                            "license_revision_pairs": sorted(ref[s])} for s in sorted(ref)}}


if __name__ == "__main__":
    if digest(PARENT) != PARENT_SHA:
        raise ValueError("Source Parquet digest mismatch")
    with TemporaryDirectory(dir=OUT) as tmp:
        candidate = Path(tmp) / TARGET.name
        build(candidate)
        proof = verify(candidate)
        if TARGET.exists() and digest(TARGET) != proof["sha256"]:
            raise FileExistsError(f"Existing target differs: {TARGET}")
        candidate.replace(TARGET)
        manifest = candidate.with_suffix(".json")
        manifest.write_text(json.dumps(proof, indent=2) + "\n")
        manifest.replace(TARGET.with_suffix(".json"))
        print(json.dumps({k: v for k, v in proof.items() if k != "sources"}))
