"""Build a single, ordered Parquet training split from the 12 audited Colibri files."""
from collections import Counter
from contextlib import ExitStack
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import string
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from colibri_pool250_build import digest, render


BASE = Path(__file__).resolve().parent
OUTPUT = BASE.parent / "outputs"
RAW = BASE / "colibri-250-raw"
ORIGINAL = OUTPUT / "colibri-pool-250m-manifesto.csv"
FINAL = OUTPUT / "colibri-pool-226m.parquet"
MANIFEST = OUTPUT / "colibri-pool-226m.json"
QWEN_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
LFM_REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"
SEED = 3407
BATCH = 8
WINDOW = 2048
ROWS = 907_495
TOKENS = 226_191_950
SCHEMA = pa.schema({
    "id": pa.string(), "original_id": pa.string(), "source": pa.string(), "source_id": pa.string(), "source_revision": pa.string(),
    "group": pa.string(), "license": pa.string(), "prompt": pa.large_string(),
    "input_ids": pa.list_(pa.int32()), "candidate_token_ids": pa.list_(pa.int32()), "gold_option": pa.int8(),
    "reference_tokens": pa.int16(),
}, metadata={
    "split": "train", "order_seed": str(SEED), "qwen_revision": QWEN_REVISION, "epoch_rows": str(ROWS),
})


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def json_string(value):
    if value is None or isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def length_band(length):
    return "short" if length <= 512 else "medium" if length <= 2048 else "long"


def order_batches(rows, keep_partial=False):
    ordered = sorted(rows, key=lambda row: row[0])
    partial = [] if keep_partial else ordered[len(ordered) // BATCH * BATCH:]
    ready = ordered[:len(ordered) - len(partial)]
    shuffled = []
    for offset in range(0, len(ready), WINDOW):
        window = sorted(ready[offset:offset + WINDOW], key=lambda item: (item[1]["tokens"], item[0]))
        # Keep the final short batch at the end or it would break the global batch boundaries.
        full = len(window) // BATCH * BATCH
        batches = [window[i:i + BATCH] for i in range(0, full, BATCH)]
        batches.sort(key=lambda batch: digest(f"{SEED}:batch:{batch[0][0]}"))
        shuffled.extend(item[1] for batch in batches for item in batch)
        shuffled.extend(item[1] for item in window[full:])
    return shuffled, partial


def main():
    qwen_path = RAW / "qwen35-2b-tokenizer.json"
    qwen = Tokenizer.from_file(str(qwen_path))
    lfm_path = RAW / "lfm3-tokenizer.json"
    lfm = Tokenizer.from_file(str(lfm_path)) if lfm_path.is_file() else None
    markers = [qwen.encode(" " + letter, add_special_tokens=False).ids for letter in string.ascii_uppercase]
    if any(len(ids) != 1 for ids in markers) or len({ids[0] for ids in markers}) != 26:
        raise ValueError("The pinned Qwen tokenizer must encode each answer as a distinct token")
    marker_ids = [ids[0] for ids in markers]
    totals = Counter()
    stats_by_source = {}
    bands = {band: Counter() for band in ("short", "medium", "long")}
    seen = set()
    rekeyed = Counter()
    sequence_hash = hashlib.sha256()

    def emit(writer, source_rows):
        prompts = []
        for row in source_rows:
            q = row["questions"]["decision"]
            prompts.append(render(row["original_id"], row["state"], q["instructions"], q["criteria"],
                                  row["gold"]["decision"]["label"]))
        encoded = qwen.encode_batch(prompts, add_special_tokens=True)
        inputs = [prompt.rsplit(" ", 1)[0] for prompt in prompts]
        lfm_lengths = [len(x.ids) for x in lfm.encode_batch(inputs, add_special_tokens=True)] if lfm else [0] * len(inputs)
        output_rows = []
        padded = 0
        for i, (row, full, prompt, text, lfm_len) in enumerate(zip(source_rows, encoded, inputs, prompts, lfm_lengths, strict=True)):
            letter = string.ascii_uppercase.index(text[-1])
            choices = len(row["questions"]["decision"]["criteria"])
            if len(full.ids) != row["tokens"] or full.ids[-1] != marker_ids[letter] or letter >= choices:
                raise ValueError(f"Reference tokenization differs for {row['id']}")
            if i % 64 == 0 and qwen.encode(prompt).ids != full.ids[:-1]:
                raise ValueError(f"The final answer token changes the prompt prefix for {row['id']}")
            kind = length_band(row["tokens"])
            bands[kind].update(rows=1, reference_tokens=row["tokens"], input_tokens=len(full.ids) - 1,
                               lfm_input_tokens=lfm_len, lfm_over_4096=lfm_len > 4096)
            totals.update(rows=1, reference_tokens=row["tokens"], input_tokens=len(full.ids) - 1)
            sequence_hash.update(row["id"].encode() + b"\n")
            output_rows.append({
                **{key: json_string(row.get(key)) for key in ("id", "original_id", "source", "source_id", "source_revision", "group", "license")},
                "prompt": prompt, "input_ids": full.ids[:-1], "candidate_token_ids": marker_ids[:choices],
                "gold_option": letter, "reference_tokens": row["tokens"],
            })
        for start in range(0, len(output_rows), 2):
            batch = output_rows[start:start + 2]
            padded += max(len(row["input_ids"]) for row in batch) * len(batch)
        totals["padded_input_tokens_micro2"] += padded
        writer.write_table(pa.Table.from_pylist(output_rows, schema=SCHEMA), row_group_size=WINDOW)

    with tempfile.TemporaryDirectory(dir=BASE, prefix="colibri-epoch-") as folder:
        scratch = Path(folder)
        partitions = [scratch / f"{i:02x}.jsonl.gz" for i in range(64)]
        with ExitStack() as stack:
            streams = [stack.enter_context(gzip.open(f, "wt", encoding="utf-8", compresslevel=1)) for f in partitions]
            with ORIGINAL.open(encoding="utf-8-sig") as manifest:
                for source in csv.DictReader(manifest):
                    source_path = (OUTPUT / source["arquivo_local"]).resolve()
                    if sha256(source_path) != source["sha256_arquivo_local"]:
                        raise ValueError(f"Audited file changed {source_path}")
                    count = Counter()
                    for row in records(source_path):
                        row["original_id"] = row["id"]
                        if row["id"] in seen:
                            row["id"] = digest(f"{row['original_id']}:{row['source']}:{row['state']}")
                            rekeyed[source["fonte"]] += 1
                            if row["id"] in seen:
                                raise ValueError(f"Repeated record with the same source, original ID and state: {row['id']}")
                        seen.add(row["id"])
                        count.update(rows=1, reference_tokens=row["tokens"])
                        row["source_revision"] = row.get("source_revision") or source["revisao"]
                        shuffle = digest(f"{SEED}:row:{row['id']}")
                        streams[int(shuffle[:2], 16) % len(streams)].write(
                            json.dumps([shuffle, row], ensure_ascii=False, separators=(",", ":")) + "\n")
                    if count != {"rows": int(source["decisoes_candidatas"]), "reference_tokens": int(source["tokens_uteis"])}:
                        raise ValueError(f"Source count differs {source['fonte']}")
                    stats_by_source[source["fonte"]] = dict(count, condition=source["status"], revision=source["revisao"])
                    print(source["fonte"], dict(count), flush=True)
        packaged = scratch / FINAL.name
        with pq.ParquetWriter(packaged, SCHEMA, compression="zstd", compression_level=3,
                              use_dictionary=["source", "license", "source_revision"]) as writer:
            remainder = []
            for n, partition in enumerate(partitions):
                ordered, remainder = order_batches(remainder + list(records(partition)), keep_partial=n == len(partitions) - 1)
                for offset in range(0, len(ordered), WINDOW):
                    emit(writer, ordered[offset:offset + WINDOW])
                print(f"Partition {n + 1}/{len(partitions)}: {totals['rows']} rows", flush=True)
        metadata = pq.ParquetFile(packaged).metadata
        if (totals["rows"], totals["reference_tokens"], len(seen), metadata.num_rows) != (ROWS, TOKENS, ROWS, ROWS):
            raise ValueError(f"The epoch content did not reconcile: {totals}")
        output_manifest = {
            "dataset": FINAL.name, "sha256": sha256(packaged), "split": "train", "order_seed": SEED,
            "ordered_ids_sha256": sequence_hash.hexdigest(), "row_groups": metadata.num_row_groups,
            "reference_batch_plan": {"epochs": 1, "global_batch_size": BATCH, "microbatch": 2, "gradient_accumulation": 4,
                                     "full_updates": ROWS // BATCH, "last_update_examples": ROWS % BATCH,
                                     "drop_last": False, "sampler": "sequential"},
            "qwen_revision": QWEN_REVISION, "reference_tokenizer_sha256": sha256(qwen_path), "epoch": dict(totals),
            "qwen_reference_bands": bands, "lfm_tokenizer_revision": LFM_REVISION if lfm else None,
            "lfm_tokenizer_sha256": sha256(lfm_path) if lfm else None,
            "source_manifest": ORIGINAL.name, "source_manifest_sha256": sha256(ORIGINAL), "sources": stats_by_source,
            "rekeyed_original_ids_by_source": dict(rekeyed),
        }
        shutil.move(packaged, FINAL)
        manifest = scratch / MANIFEST.name
        manifest.write_text(json.dumps(output_manifest, indent=2, ensure_ascii=False) + "\n")
        shutil.move(manifest, MANIFEST)
    print(json.dumps(output_manifest["epoch"]), output_manifest["sha256"], flush=True)


if __name__ == "__main__":
    main()
