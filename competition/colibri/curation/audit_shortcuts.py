"""Measure context-free heuristics on the frozen epoch, split by source group."""
import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
from string import ascii_uppercase

import pyarrow.parquet as pq


FROZEN = "5ac7349240a4090cd6cafb3ae5a6ab54923539ced0bae02100130853174814e8"
LABEL = re.compile(r"^([A-Z])\. ", re.MULTILINE)
BOUNDARIES = (296072, 592136, 888200)


def alternatives(prompt, width):
    body = prompt.rpartition("\n\nQuestion: ")[2].removesuffix("\nAnswer:")
    labels = list(LABEL.finditer(body))
    if "".join(m[1] for m in labels) != ascii_uppercase[:width]:
        return None
    ends = [m.start() for m in labels[1:]] + [len(body)]
    values = [body[m.end():end].strip() for m, end in zip(labels, ends, strict=True)]
    if len(set(values)) != width or not all(values):
        return None
    return values


def tied_rate(values, gold, select):
    best = select(values)
    return (1 / values.count(best)) if values[gold] == best else 0.0


def audit(path):
    with path.open("rb") as data:
        if file_digest(data, "sha256").hexdigest() != FROZEN:
            raise ValueError("Unexpected training pool")
    table = pq.ParquetFile(path)
    columns = ["source", "group", "prompt", "candidate_token_ids", "gold_option", "reference_tokens"]
    estimates = defaultdict(Counter)
    position = defaultdict(Counter)
    thirds = [defaultdict(Counter) for _ in BOUNDARIES]
    results = defaultdict(Counter)
    totals = Counter()
    for fit in (True, False):
        row_number = 0
        for batch in table.iter_batches(columns=columns, batch_size=4096):
            for source, group, prompt, ids, gold, tokens in zip(*(c.to_pylist() for c in batch.columns), strict=True):
                third = sum(row_number >= end for end in BOUNDARIES)
                row_number += 1
                width = len(ids)
                if fit:
                    thirds[third][source].update(rows=1, reference_tokens=tokens)
                if not group:
                    raise ValueError("Source group missing")
                key = sha256(("colibri-options-v1\0" + source + "\0" + group).encode()).digest()
                if (int.from_bytes(key[:8], "big") % 3 == 0) != fit:
                    continue
                options = alternatives(prompt, width)
                if fit:
                    totals["fit_rows"] += 1
                    position[source, width][gold] += 1
                else:
                    totals["evaluation_rows"] += 1
                    counter = results[source]
                    count = position[source, width]
                    prior = [count[i] for i in range(width)]
                    best_letter = tied_rate(prior, gold, max)
                    counter.update(rows=1, position=best_letter, uniform=1 / width)
                if not options:
                    if not fit:
                        counter["ambiguous_rendering"] += 1
                    continue
                ordered = sorted(options)
                option_set = sha256(json.dumps(ordered, ensure_ascii=False).encode()).digest()
                observed = ordered.index(options[gold])
                if fit:
                    estimates[source, option_set][observed] += 1
                    continue
                wins = estimates.get((source, option_set), {})
                length = [len(option) for option in options]
                use_catalog = sum(wins.values()) >= 5
                catalog = tied_rate([wins.get(i, 0) for i in range(width)], observed, max) if use_catalog else best_letter
                counter.update(parsed=1, seen_five_times=int(use_catalog), set_or_position=catalog,
                               position_on_parsed=best_letter, uniform_on_parsed=1 / width,
                               longest=tied_rate(length, gold, max), shortest=tied_rate(length, gold, min))
        if row_number != BOUNDARIES[-1]:
            raise ValueError("Epoch row count")
    if sum(totals.values()) != BOUNDARIES[-1]:
        raise ValueError("Diagnostic split coverage")
    def rates(counter):
        return {**{k:counter[k] for k in ("rows", "parsed", "ambiguous_rendering", "seen_five_times")},
                **{k:counter[k] / counter["rows"] for k in ("position", "uniform")},
                **{k:counter[k] / counter["parsed"] for k in
                   ("set_or_position", "position_on_parsed", "uniform_on_parsed", "longest", "shortest")}}
    return {"pool_sha256":FROZEN, "fit_and_evaluation":dict(totals),
            "protocol":"Group-hash 1/3 fit, 2/3 diagnostic only within training data. Ties receive uniform fractional credit. "
                       "Position learned by source and width; candidate-set modal answer learned by source and exact unordered "
                       "option text with at least 5 fit occurrences, otherwise position. Option text length counts Unicode "
                       "characters. Ambiguous marker parses are excluded only from text comparisons.",
            "overall":rates(sum(results.values(), Counter())),
            "sources":{source:rates(value) for source,value in sorted(results.items())},
            "ordered_epoch_thirds":[dict(end_row=end, sources=dict(mix)) for end,mix in zip(BOUNDARIES,thirds,strict=True)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pool", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.pool)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
