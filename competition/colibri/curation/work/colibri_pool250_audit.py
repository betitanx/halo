"""Audit the materialized training candidates across sources and the public S1-Arena files."""
from collections import Counter, defaultdict, deque
import gzip
import json
import re
import time

import pyarrow.parquet as parquet
from tokenizers import Tokenizer

from colibri_pool250_build import ROOT, OUT, RAW, digest, jsonl, norm, render


def text_parts(value):
    if isinstance(value, str):
        yield value
        if value.startswith(("{", "[")):
            try:
                decoded = json.loads(value)
            except json.JSONDecodeError:
                pass
            else:
                yield from text_parts(decoded)
    if isinstance(value, dict):
        for item in value.values():
            yield from text_parts(item)
    if isinstance(value, list):
        for item in value:
            yield from text_parts(item)


def fingerprints(value, min_words=9):
    for item in text_parts(value):
        for part in re.split(r"\n\s*\n", item):
            key = norm(part)
            if key.count(" ") >= min_words - 1:
                yield digest(key)


def reserves():
    kept = set()
    stat = Counter()
    paths = sorted(RAW.glob("s1arena-*.parquet"))
    if len(paths) != 16:
        raise ValueError(f"Expected 16 S1-Arena public files, found {len(paths)}")
    for path in paths:
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=512, columns=["request"]):
            for row in batch.to_pylist():
                request = json.loads(row["request"])
                kept.update(fingerprints(request["state"]))
                stat["s1arena_publico"] += 1
    fixture = json.loads((ROOT / "nadia2-public-eval" / "fixture.json").read_text())
    for row in fixture:
        kept.update(fingerprints(row["state"]))
        stat["fixture_local"] += 1
    paths = sorted((ROOT / "amostra-fontes" / "historico").glob("*.jsonl.gz"))
    for path in paths:
        if not re.fullmatch(r"[a-f0-9]{64}\.jsonl\.gz", path.name):
            continue
        try:
            for row in jsonl(path):
                kept.update(fingerprints(row.get("estado")))
                stat["historico_textual"] += 1
        except (EOFError, gzip.BadGzipFile, json.JSONDecodeError):
            stat["historicos_incompletos"] += 1
    return kept, stat


def drop_groups(rows):
    buckets = defaultdict(list)
    for row in rows:
        answer = int(row["gold"]["decision"]["label"])
        question = row["state"].rsplit("\n\n", 1)[-1].lower()
        scale = len(str(answer))
        kind = "date" if re.search(r"\b(?:year|century|when|date)\b", question) else "count"
        buckets[(kind, scale)].append(row)
    for cases in buckets.values():
        queues = defaultdict(deque)
        for row in sorted(cases, key=lambda item: item["id"]):
            queues[row["gold"]["decision"]["label"]].append(row)
        while len(queues) >= 4:
            labels = sorted(queues, key=lambda answer: (-len(queues[answer]), digest(answer)))[:4]
            group = [queues[label].popleft() for label in labels]
            for label in labels:
                if not queues[label]:
                    del queues[label]
            yield group, {label: label for label in labels}


def main():
    protected, reserves_stat = reserves()
    tokenizer = Tokenizer.from_file(str(RAW / "qwen35-2b-tokenizer.json"))
    seen = set()
    reports = {}
    audit_dir = OUT / "checked"
    audit_dir.mkdir(exist_ok=True)
    order = ("sn92", "eikos", "presto", "glaive", "taskmaster", "wanli", "drop", "vitaminc", "hh", "graphsyn", "multi", "pile")
    for name in order:
        if name in {"graphsyn", "multi", "pile"}:
            result = OUT / f"{name}-contagem.json"
            for _ in range(60):
                if result.exists() and (name != "pile" or len(json.loads(result.read_text())["shards"]) > 3):
                    break
                time.sleep(2)
            else:
                raise TimeoutError(f"Candidate source is incomplete: {name}")
        source = OUT / f"{name}.jsonl.gz"
        if not source.exists():
            continue
        counts = Counter()
        pending = []

        def flush(output):
            encodings = tokenizer.encode_batch([render(r["id"], r["state"], r["questions"]["decision"]["instructions"],
                                                        r["questions"]["decision"]["criteria"], r["gold"]["decision"]["label"])
                                                 for r in pending], add_special_tokens=True) if name == "drop" else (None for _ in pending)
            for row, encoded in zip(pending, encodings, strict=True):
                length = len(encoded.ids) if encoded else row["tokens"]
                row["tokens"] = length
                counts["decisoes"] += 1
                counts["tokens"] += length
                counts[f"tokens_{'curtos' if length <= 512 else 'medios' if length <= 2048 else 'longos'}"] += length
                output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            pending.clear()

        with gzip.open(audit_dir / source.name, "wt", compresslevel=1) as output:
            records = jsonl(source)
            groups = drop_groups(records) if name == "drop" else (([row], None) for row in records)
            for group, choices in groups:
                keys = [digest(norm(row["state"])) for row in group]
                if any(key in seen for key in keys):
                    counts["duplicadas_no_corpus"] += len(group)
                    continue
                if any(key in protected or any(part in protected for part in fingerprints(row["state"]))
                       for key, row in zip(keys, group, strict=True)):
                    counts["colisao_reservas"] += len(group)
                    continue
                seen.update(keys)
                for row in group:
                    if choices:
                        row["questions"]["decision"]["criteria"] = choices
                    pending.append(row)
                if len(pending) >= 512:
                    flush(output)
            flush(output)
        reports[name] = dict(counts)
        print(name, reports[name], flush=True)
    (OUT / "auditoria.json").write_text(json.dumps({"reservas": dict(reserves_stat), "lotes": reports}, indent=2))


if __name__ == "__main__":
    main()
