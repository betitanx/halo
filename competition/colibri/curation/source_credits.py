"""Recover source links and generation attributions for the exact training rows."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import file_digest
import io
import json
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import pyarrow.parquet as pq


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def sources(pool, raw, drop_archive, target):
    if digest(pool) != "5ac7349240a4090cd6cafb3ae5a6ab54923539ced0bae02100130853174814e8":
        raise ValueError("Expected the frozen training pool")
    if digest(drop_archive) != "39d2278a29fd729de301b111a45f434c24834f40df8f4ff116d864589e3249d6":
        raise ValueError("Unexpected original DROP archive")
    raw_hashes = json.loads(Path(__file__).with_name("input-digests.json").read_bytes())
    sn92_files = sorted(raw.glob("sn92-*.jsonl.gz"))
    if {p.name for p in sn92_files} != {name for name in raw_hashes if name.startswith("sn92-") and name.endswith(".jsonl.gz")}:
        raise ValueError("Incomplete SN92 input collection")
    for path in (raw / "eikos-0.parquet", raw / "vitaminc-0.parquet", *sn92_files):
        if digest(path) != raw_hashes[path.name]["sha256"]:
            raise ValueError(f"Source revision differs for {path.name}")
    selected = {}
    for chunk in pq.ParquetFile(pool).iter_batches(columns=["source","source_id","group"]):
        for r in chunk.to_pylist():
            if r["source"] not in ("vitaminc","drop","multi","sn92","eikos"):
                continue
            group = selected.setdefault(r["source"], {})
            if r["source_id"] in group:
                raise ValueError("Duplicate native source ID")
            group[r["source_id"]] = r["group"]

    with ZipFile(drop_archive) as archive:
        with archive.open("drop_dataset/drop_dataset_train.json") as stream:
            passages = json.load(stream)
    rows = []
    for query, group in selected["drop"].items():
        passage = passages[group]
        url = passage["wiki_url"]
        if urlsplit(url).hostname != "en.wikipedia.org" or not any(q["query_id"] == query for q in passage["qa_pairs"]):
            raise ValueError("DROP question is inconsistent with its Wikipedia passage")
        rows.append(("drop",query,group,url))
    for batch in pq.ParquetFile(raw / "vitaminc-0.parquet").iter_batches(columns=["unique_id","page","wiki_revision_id","FEVER_id"]):
        for r in batch.to_pylist():
            native = r["unique_id"]
            if native in selected["vitaminc"]:
                revision = str(r["wiki_revision_id"])
                if not revision.isdecimal() or r["FEVER_id"] or r["page"] != selected["vitaminc"][native]:
                    raise ValueError("VitaminC revision identity mismatch")
                rows.append(("vitaminc",native,r["page"],"https://en.wikipedia.org/wiki/Special:PermanentLink/" + revision))
    for native, celex in selected["multi"].items():
        if native != celex or not celex.isalnum():
            raise ValueError("Invalid CELEX document identifier")
        rows.append(("multi",native,celex,"https://eur-lex.europa.eu/legal-content/AUTO/?uri=CELEX:" + celex))

    expected = {(source, key) for source in ("vitaminc","drop","multi") for key in selected[source]}
    if len(rows) != len(expected) or {(s, k) for s, k, _, _ in rows} != expected:
        raise ValueError("Incomplete source credits")
    target.mkdir(parents=True, exist_ok=True)
    with (target / "article-links.csv.gz").open("wb") as out:
        with gzip.GzipFile(fileobj=out, mode="wb", filename="", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
                writer = csv.writer(text, lineterminator="\n")
                writer.writerow(("source", "source_id", "article_or_group", "source_url"))
                writer.writerows(sorted(rows))

    eikos_writers, eikos_labels = Counter(), Counter()
    seen = set()
    for batch in pq.ParquetFile(raw / "eikos-0.parquet").iter_batches(columns=["id","item_writer","upstream","label_source","source"]):
        for r in batch.to_pylist():
            if r["id"] not in selected["eikos"]:
                continue
            if r["upstream"] or r["id"] in seen:
                raise ValueError("Unexpected Eikos derivative or duplicate")
            seen.add(r["id"])
            eikos_writers[r["item_writer"] or "unrecorded"] += 1
            eikos_labels[r["label_source"] or "unrecorded"] += 1
    if seen != set(selected["eikos"]):
        raise ValueError("Eikos metadata coverage mismatch")

    sn_generators, sn_verifiers = Counter(), Counter()
    seen = set()
    for path in sn92_files:
        with gzip.open(path, "rt") as stream:
            for line in stream:
                r = json.loads(line)
                if r["id"] not in selected["sn92"]:
                    continue
                g = r["generator"]
                if (r["id"] in seen or g["family"] != "code" or r["licence"] != "CC-BY-4.0" or r["gold_basis"] != "programmatic"):
                    raise ValueError("SN92 license, generator or label provenance mismatch")
                seen.add(r["id"])
                sn_generators[g["model"]] += 1
                sn_verifiers.update(v["model"] for v in r.get("verifiers") or [])
    if seen != set(selected["sn92"]):
        raise ValueError("SN92 metadata coverage mismatch")
    report = {"linked_rows": dict(Counter(r[0] for r in rows)), "links_sha256": digest(target / "article-links.csv.gz"),
              "sn92": {"native_rows": len(seen), "programmatic_gold_rows": len(seen),
                       "upstream_generators": dict(sn_generators), "upstream_verifier_appearances": dict(sn_verifiers)},
              "eikos": {"native_rows": sum(eikos_writers.values()), "upstream_item_writer": dict(eikos_writers),
                        "upstream_label_source": dict(eikos_labels), "rows_with_external_upstream": 0}}
    (target / "source-audit.json").write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("pool", "raw", "drop-archive", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    sources(args.pool, args.raw, args.drop_archive, args.out)
