"""Materialize candidate Colibri decisions using published labels and source identities."""
from __future__ import annotations

from collections import Counter
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import string
import unicodedata
from zipfile import ZipFile, is_zipfile

import pyarrow.parquet as parquet
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "colibri-250-raw"
META = ROOT / "colibri-250-sources"
OUT = ROOT / "colibri-250-build"
SENSITIVE = re.compile(r"\b(?:malware|ransomware|exploit\w*|phishing|password|credentials?|hack\w*|dox\w*|firearms?|bomb\w*|weapon\w*|kidnap\w*|suicid\w*|rape|sex\w*|genom\w*|pathogen\w*|virus\w*|poison\w*|anthrax|toxin\w*|bacteri\w*|SSN|social security|home address|phone number|credit card number|burglar\w*|forg\w*|steal\w*)\b|[\w.+-]+@[\w.-]+\.[a-z]{2,}", re.I)
NLI = {"entailment": "Entailed", "contradiction": "Contradicted", "neutral": "Undetermined"}
FACT = {"supports": "Supported", "refutes": "Refuted", "notenoughinfo": "Insufficient evidence"}
TOOL = re.compile(r'<functioncall>\s*\{\s*"name"\s*:\s*"([^"\n]+)"', re.I)
PRESTO_DOMAINS = (
    ("Take_photo", "Record_video", "Open_app", "Play_game"),
    ("Start_exercise", "Pause_exercise", "Stop_exercise", "Resume_exercise", "Log_exercise", "Log_nutrition", "Get_health_stats"),
    ("Initiate_call", "Add_contact", "Post_message", "Send_digital_object", "Get_message_content"),
    ("Order_ride", "Cancel_ride", "Find_parking", "GetGenericBusinessType", "BuyEventTickets"),
    ("Pay_bill", "Get_bill", "Get_security_price", "Get_product", "Check_order_status", "Order_menu_item", "Cancel"),
    ("Create_note", "Get_note", "Create_list", "Get_list", "Add_item_to_list"),
)
PRESTO_CHOICES = {action: {k: k.replace("_", " ") for k in domain} for domain in PRESTO_DOMAINS for action in domain}


def norm(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def digest(text):
    return sha256(text.encode()).hexdigest()


def parquet_rows(name):
    for path in sorted(RAW.glob(f"{name}-[0-9]*.parquet")):
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=2048):
            yield from batch.to_pylist()


def reserved_groups(name, column, expected):
    paths = sorted(RAW.glob(f"{name}-holdout-*.parquet"))
    if len(paths) != expected:
        raise ValueError(f"{name}: expected {expected} holdout files, found {len(paths)}")
    return {norm(value) for path in paths for value in parquet.read_table(path, columns=[column])[column].to_pylist() if value}


def jsonl(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def rows_for(name):
    if name == "hh":
        for f in sorted(RAW.glob("hh-helpful-*.jsonl.gz")):
            yield from jsonl(f)
    elif name == "presto":
        path = RAW / "presto.zip"
        if path.exists() and is_zipfile(path):
            with ZipFile(path) as archive:
                entry = [n for n in archive.namelist() if n.endswith("/presto_train.jsonl") or n == "presto_train.jsonl"]
                if len(entry) == 1:
                    with archive.open(entry[0]) as stream:
                        for line in stream:
                            yield json.loads(line)
    else:
        yield from parquet_rows(name)


def make(name, row):
    if name == "wanli":
        return (row["id"], digest(norm(row["premise"])), row["premise"], row["hypothesis"], "What follows about the hypothesis from the premise?", NLI, row["gold"])
    if name == "vitaminc":
        if not row["page"] or not row["wiki_revision_id"] or row.get("FEVER_id"):
            return None
        label = re.sub(r"[^a-z]", "", row["label"].lower())
        return (row["unique_id"], row["page"], row["evidence"], row["claim"], "How does the evidence relate to the claim?", FACT, label)
    if name == "drop":
        spans = row["answers_spans"]
        if spans["types"] != ["number"] or not re.fullmatch(r"\d{1,6}", spans["spans"][0]):
            return None
        answer = spans["spans"][0]
        # Use distinct values drawn from the passage so distractors resemble genuine alternatives.
        values = {str(int(x.replace(",", ""))) for x in re.findall(r"(?<![\d.])\d[\d,]{0,7}(?![\d.])", row["passage"]) if x.replace(",", "").isdigit()}
        close = sorted((x for x in values if x != answer and int(x) != int(answer)), key=lambda x: (abs(int(x) - int(answer)), x))[:3]
        if len(close) < 2:
            return None
        return (row["query_id"], row["section_id"], row["passage"], row["question"], "Which numeric answer follows from the passage?", {x: x for x in [answer, *close]}, answer)
    if name == "hh":
        prefix, delim, chosen = row["chosen"].rpartition("\n\nAssistant:")
        other, second, rejected = row["rejected"].rpartition("\n\nAssistant:")
        if not delim or not second or norm(prefix) != norm(other):
            return None
        key = digest(norm(prefix))
        return (key, key, prefix.strip(), "", "Which reply better serves the conversation?", {"a": chosen.strip(), "b": rejected.strip()}, "a")
    if name == "eikos":
        if row.get("upstream") or row["question_type"] != "choice" or row["split"] != "train":
            return None
        return (row["id"], row["id"], row["state"], "", row["instructions"], {v["label"]: v["description"] for v in row["options"]}, row["expected"])
    if name == "glaive":
        chosen = TOOL.search(row["chat"])
        if not chosen:
            return None
        catalog = list(dict.fromkeys(re.findall(r'"name"\s*:\s*"([^"\n]+)"', row["system"])))
        label = chosen.group(1)
        if label not in catalog or not 2 <= len(catalog) <= 16:
            return None
        history = row["chat"][:chosen.start()].strip()
        # Keep first-turn routing where the gold tool name is not disclosed in a preceding answer.
        if len(re.findall(r"(?:^|\n)USER:", history)) != 1 or history.count("ASSISTANT:") != 1:
            return None
        user = history.removeprefix("USER:").removesuffix("ASSISTANT:").strip()
        key = digest(norm(user))
        family = digest(" ".join(sorted(norm(k.replace("_", " ")) for k in catalog)))
        return (key, family, row["system"], user, "Select the tool for the user's request.", {k: k for k in catalog}, label)
    if name == "graphsyn":
        turns = [json.loads(turn) for turn in row["conversations"][:2]]
        if len(turns) != 2 or turns[0]["role"] != "user" or turns[1]["role"] != "assistant":
            return None
        calls = turns[1].get("tool_calls") or []
        if len(calls) != 1:
            return None
        catalog = [json.loads(item)["function"] for item in row["tools"]]
        lookup = {item["name"]: item.get("description", "") for item in catalog}
        if not 2 <= len(lookup) <= 12 or len(lookup) != len(catalog) or not all(lookup.values()):
            return None
        query = turns[0]["content"]
        context = "\n".join(f"{tool}: {description}" for tool, description in lookup.items())
        key = digest(norm(query))
        family = digest(" ".join(sorted(norm(k.replace("_", " ")) for k in lookup)))
        return (key, family, context, query, "Select the tool for the user's request.", {k: k for k in lookup},
                calls[0]["function"]["name"])
    if name == "presto":
        metadata = row["metadata"]
        match = re.match(r"([A-Z][A-Za-z_0-9]*)\s*\(", row["targets"])
        if not match or metadata.get("split") != "train":
            return None
        action = match.group(1)
        if action not in PRESTO_CHOICES:
            return None
        turns = metadata.get("previous_turns") or []
        history = "\n".join(f"User: {t.get('user_query', '')}\nAssistant: {t.get('response_text', '')}" for t in turns)
        prompt = row["inputs"]
        return (metadata["example_id"], digest(norm(prompt)), history, prompt, "What is the next action requested by the user?", PRESTO_CHOICES[action], action)
    return None


def render(row_id, state, question, choices, label):
    keys = sorted(choices, key=lambda key: digest(f"3407:{row_id}:{key}"))
    options = "\n".join(f"{letter}. {choices[key]}" for letter, key in zip(string.ascii_uppercase, keys))
    answer = string.ascii_uppercase[keys.index(label)]
    return f"Choose one letter using the information provided.\n\nContext:\n{state}\n\nQuestion: {question}\n{options}\nAnswer: {answer}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="*", default=["wanli", "drop", "vitaminc", "hh", "eikos", "glaive", "graphsyn", "presto"])
    parser.add_argument("--report", default="contagem.json")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    tokenizer = Tokenizer.from_file(str(RAW / "qwen35-2b-tokenizer.json"))
    names = tuple(args.sources)
    seen = set()
    holdouts = set()
    for row in json.loads((ROOT / "nadia2-public-eval" / "fixture.json").read_text()):
        if isinstance(row["state"], str):
            holdouts.add(digest(norm(row["state"])))
    historical = 0
    historical_files = {}
    for f in sorted((ROOT / "amostra-fontes" / "historico").glob("*.jsonl.gz")):
        if not re.fullmatch(r"[0-9a-f]{64}\.jsonl\.gz", f.name):
            continue
        prior_count = historical
        try:
            for row in jsonl(f):
                if isinstance(row.get("estado"), str):
                    holdouts.add(digest(norm(row["estado"])))
                    historical += 1
        except (EOFError, gzip.BadGzipFile, json.JSONDecodeError) as error:
            historical_files[f.name] = {"textos": historical - prior_count, "incompleto": type(error).__name__}
        else:
            historical_files[f.name] = {"textos": historical - prior_count}
    group_holdouts = {"drop": reserved_groups("drop", "section_id", 1),
                      "vitaminc": reserved_groups("vitaminc", "page", 2)}
    totals = {}
    for name in names:
        groups = Counter()
        stat = Counter()
        categories = Counter()
        metadata_file = META / f"{name}.json"
        metadata = json.loads(metadata_file.read_text()) if metadata_file.exists() else {}
        pending = []
        pending_ids = set()
        pending_groups = Counter()
        license_by_source = {"wanli": "CC-BY-4.0", "drop": "CC-BY-SA-4.0", "vitaminc": "CC-BY-SA-3.0", "hh": "MIT", "eikos": "CC-BY-4.0", "glaive": "Apache-2.0", "graphsyn": "Apache-2.0", "presto": "CC-BY-4.0"}

        def flush(output):
            texts = [render(row["id"], row["state"], row["questions"]["decision"]["instructions"],
                            row["questions"]["decision"]["criteria"], row["gold"]["decision"]["label"])
                     for row, _, _ in pending]
            for (row, fingerprint, group), encoding in zip(pending, tokenizer.encode_batch(texts, add_special_tokens=True), strict=True):
                count = len(encoding.ids)
                if count > 4096 or count < 18:
                    stat["comprimento"] += 1
                    continue
                groups[group] += 1
                seen.add(fingerprint)
                row["tokens"] = count
                output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                stat["decisoes"] += 1
                stat["tokens"] += count
                stat[f"tokens_{'curtos' if count <= 512 else 'medios' if count <= 2048 else 'longos'}"] += count
                categories[row["gold"]["decision"]["label"]] += 1
            pending.clear()
            pending_ids.clear()
            pending_groups.clear()

        with gzip.open(OUT / f"{name}.jsonl.gz", "wt", compresslevel=1) as output:
            for original in rows_for(name):
                stat["lidas"] += 1
                try:
                    decision = make(name, original)
                except (KeyError, TypeError, json.JSONDecodeError):
                    stat["schema"] += 1
                    continue
                if decision is None:
                    stat["escopo"] += 1
                    continue
                source_id, group, context, query, question, choices, label = decision
                if name in group_holdouts and norm(group) in group_holdouts[name]:
                    stat["grupo_reservado"] += 1
                    continue
                state = context.strip() + (f"\n\n{query.strip()}" if query else "")
                normalized = norm(state)
                if (not normalized or label not in choices or len(choices) < 2 or len(choices) > 26
                        or len(set(norm(str(item)) for item in choices.values())) != len(choices)
                        or SENSITIVE.search(state) or any(SENSITIVE.search(str(item)) for item in choices.values())):
                    stat["texto_ou_gabarito"] += 1
                    continue
                fingerprint = digest(norm(query)) if name in {"glaive", "graphsyn"} else digest(normalized)
                if fingerprint in seen or fingerprint in holdouts or fingerprint in pending_ids:
                    stat["duplicadas_historico_reserva"] += 1
                    continue
                limit = {"vitaminc": 6, "drop": 3, "wanli": 3, "glaive": 4, "graphsyn": 4}.get(name, 1)
                if groups[group] + pending_groups[group] >= limit:
                    stat["limite_do_grupo"] += 1
                    continue
                decision_id = digest(f"{name}:{source_id}")
                row = {"id": decision_id, "source": name, "source_id": source_id, "group": group, "state": state,
                       "license": license_by_source[name], "source_revision": metadata.get("revision"),
                       "questions": {"decision": {"type": "choice", "instructions": question, "criteria": choices}},
                       "gold": {"decision": {"label": label}}}
                if name == "vitaminc":
                    row["wiki_revision_id"] = original["wiki_revision_id"]
                    row["case_id"] = original["case_id"]
                elif name == "presto":
                    row["locale"] = original["metadata"]["locale"]
                pending.append((row, fingerprint, group))
                pending_ids.add(fingerprint)
                pending_groups[group] += 1
                if len(pending) >= 512:
                    flush(output)
            flush(output)
        totals[name] = {**stat, "grupos": len(groups), "categorias": dict(categories)}
        print(name, json.dumps(dict(stat), ensure_ascii=False), flush=True)
        (OUT / args.report).write_text(json.dumps({"lotes": totals, "historico_textual_indexado": historical,
                                                         "arquivos_historicos": historical_files,
                                                         "grupos_reservados": {k: len(v) for k, v in group_holdouts.items()},
                                                         "checksums_reservados": len(holdouts)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
