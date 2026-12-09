"""Measure the choice-compatible, structurally distinct Procedural Pile training subset."""
from collections import Counter
import gzip
import json
import re

import pyarrow.parquet as parquet
from tokenizers import Tokenizer

from colibri_pool250_build import META, OUT, RAW, SENSITIVE, digest, norm, parquet_rows, render


BINARY = {
    "game_forced_win": ("yes", "no"),
    "table_equivalence": ("yes", "no"),
    "defeasible_nli": ("yes", "no", "maybe"),
    "qualitative_causal_reasoning": ("increase", "decrease", "no_association", "ambiguous"),
    "most_probable_outcome": ("a", "b", "equal"),
}
LISTED = {
    "belief_tracking": "containers",
    "reference_tracking": "boxes",
    "game_best_move": "legal_moves",
}
TASKS = set(BINARY) | set(LISTED) | {"analogical_case_matching", "table_statistics", "qualitative_reasoning"}
UNIVARIATE = re.compile(r"(?m)^\s+(?:- )?([A-Za-z][A-Za-z0-9_]*)\s*:")


def choose(row, metadata):
    task, answer = row["task"], row["answer"].strip()
    prompt = row["prompt"].strip()
    if task in BINARY:
        options = BINARY[task]
        answer = answer.casefold()
        if task == "most_probable_outcome":
            prompt = prompt.rsplit("The answer is exactly one of:", 1)[0].strip()
            return prompt, {"a": "First statement", "b": "Second statement", "equal": "Equally probable"}, answer
    elif task in LISTED:
        options = sorted(set(str(value) for value in metadata.get(LISTED[task], [])))
        if task == "game_best_move" and len(set(metadata.get("move_scores", {}).values())) < 2:
            return None
        scores = metadata.get("move_scores", {})
        if task == "game_best_move" and (answer not in scores or list(scores.values()).count(scores[answer]) != 1):
            return None
    elif task == "analogical_case_matching":
        options = [case["id"] for case in metadata.get("cases", [])]
        if metadata.get("allow_no_match") and isinstance(metadata.get("no_match"), str):
            options.append(metadata["no_match"])
        if len(metadata.get("matching_case_ids", [])) > 1:
            return None
    elif task == "table_statistics":
        table = metadata.get("table", "")
        if not table or not re.fullmatch(r"[A-Z][A-Z0-9]*", answer):
            return None
        first_row = table.splitlines()[0]
        if "," in first_row:
            options = re.findall(r"\b[A-Z][A-Z0-9]*\b", first_row)
        else:
            options = UNIVARIATE.findall(table)
        options = sorted({value for value in options if re.fullmatch(r"[A-Z][A-Z0-9]*", value)})
    elif task == "qualitative_reasoning":
        match = re.search(r"The answer is exactly one of:\s*([^\n.]+)", prompt)
        if not match:
            return None
        options = [value.strip() for value in match[1].split(",")]
        prompt = prompt[:match.start()].strip()
    else:
        return None
    return prompt, {value: value.replace("_", " ") for value in options}, answer


def heldout_keys(paths):
    keys = set()
    for path in paths:
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=2048):
            for row in batch.to_pylist():
                if row["task"] in TASKS:
                    key = json.loads(row["metadata"]).get("_deduplication_key")
                    if key:
                        keys.add((row["task"], key))
    return keys


def main():
    OUT.mkdir(exist_ok=True)
    revision = json.loads((META / "pile.json").read_text())["sha"]
    tokenizer = Tokenizer.from_file(str(RAW / "qwen35-2b-tokenizer.json"))
    heldout = heldout_keys([RAW / "pile-holdout-test.parquet"])
    seen = set()
    shapes = Counter()
    total = Counter()
    by_task = {task: Counter() for task in sorted(TASKS)}
    pending = []

    def flush(output):
        batch = [render(r["id"], r["state"], r["questions"]["decision"]["instructions"], r["questions"]["decision"]["criteria"],
                        r["gold"]["decision"]["label"]) for r in pending]
        for row, encoded in zip(pending, tokenizer.encode_batch(batch, add_special_tokens=True), strict=True):
            count = len(encoded.ids)
            stat = by_task[row["group"]]
            if count > 4096:
                stat["comprimento"] += 1
                continue
            if stat["tokens"] + count > 12_000_000:
                stat["limite_tarefa"] += 1
                continue
            row["tokens"] = count
            stat["decisoes"] += 1
            stat["tokens"] += count
            stat[f"tokens_{'curtos' if count <= 512 else 'medios' if count <= 2048 else 'longos'}"] += count
            output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        pending.clear()

    with gzip.open(OUT / "pile.jsonl.gz", "wt", compresslevel=1) as out:
        for row in parquet_rows("pile"):
            total["lidas"] += 1
            task = row["task"]
            if task not in TASKS or row["mode"] != "instruct" or row["level"] < 1:
                continue
            stat = by_task[task]
            stat["lidas_no_escopo"] += 1
            try:
                metadata = json.loads(row["metadata"])
                result = choose(row, metadata)
            except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                stat["schema"] += 1
                continue
            key = metadata.get("_deduplication_key")
            if not result or not key:
                stat["escopo"] += 1
                continue
            prompt, options, answer = result
            if answer not in options or not 2 <= len(options) <= 16 or SENSITIVE.search(prompt):
                stat["texto_ou_gabarito"] += 1
                continue
            identity = (task, key)
            prompt_id = digest(norm(prompt))
            if identity in heldout or identity in seen or prompt_id in seen:
                stat["duplicadas_reserva_ou_lote"] += 1
                continue
            shape = (task, row["level"], digest(norm(re.sub(r"-?\d+", " number ", prompt))))
            if shapes[shape] >= 3:
                stat["limite_variante_numerica"] += 1
                continue
            shapes[shape] += 1
            seen.update((identity, prompt_id))
            decision_id = digest(f"procedural-pile:{task}:{key}")
            pending.append({"id": decision_id, "source": "procedural-pile", "source_revision": revision,
                            "group": task, "source_id": key, "level": row["level"], "state": prompt, "license": "CC-BY-4.0",
                            "questions": {"decision": {"type": "choice", "instructions": "Select the answer to the problem.", "criteria": options}},
                            "gold": {"decision": {"label": answer}}})
            if len(pending) >= 512:
                flush(out)
        flush(out)

    for stat in by_task.values():
        for key in ("decisoes", "tokens", "tokens_curtos", "tokens_medios", "tokens_longos"):
            total[key] += stat[key]
    report = {"revisao": revision, "shards": [path.name for path in sorted(RAW.glob("pile-[0-9]*.parquet"))],
              "chaves_reservadas_no_teste": len(heldout), "niveis_aceitos": ">=1",
              "totais": dict(total), "por_tarefa": {task: dict(stat) for task, stat in by_task.items()}}
    (OUT / "pile-contagem.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
