"""Measure native typed decisions and multilabel legal decisions with pinned provenance."""
from collections import Counter
import gzip
import json
import re
import sys
import tarfile

from tokenizers import Tokenizer

from colibri_pool250_build import META, RAW, OUT, SENSITIVE, digest, jsonl, norm, render


def sn92(stat):
    files = sorted(RAW.glob("sn92-*.jsonl.gz"))
    if len(files) != 11:
        raise ValueError("Expected all eleven SN92 training files")
    blocked = {"coding_data_it", "safety_security_harm", "tools_agent_routing"}
    allowed = {"code", "programmatic", "qwen", "google", "deepseek-ai", "zai-org"}
    for path in files:
        for row in jsonl(path):
            stat["lidas"] += 1
            ancestry = row.get("ancestry") or {}
            generator = row.get("generator") or {}
            if (row.get("split") != "public_train" or row["licence"] not in {"CC-BY-4.0", "CC0-1.0"}
                    or row.get("category") in blocked or not row.get("lang_verified")
                    or row.get("gold_basis") != "programmatic" or ancestry.get("author_family") not in allowed
                    or ancestry.get("translation_of") or row.get("lane") == "reuse"
                    or generator.get("model") not in {"code", "code+bank"}):
                stat["escopo"] += 1
                continue
            question = row["question"]
            criteria = question["criteria"]
            if isinstance(criteria, list):
                choices = {str(i): re.sub(r"^\d+\s*:\s*", "", text, count=1) for i, text in enumerate(criteria)}
            else:
                choices = {str(k): str(v) for k, v in criteria.items()}
            answer = str(row["expected"]).lower() if row["qtype"] == "noul" else str(row["expected"])
            state = row["state"] if isinstance(row["state"], str) else json.dumps(row["state"], sort_keys=True, ensure_ascii=False)
            root = ancestry.get("cf_pair") or ancestry.get("root") or row["id"]
            yield row["id"], root, row["category"], state, question["instructions"], choices, answer, row["licence"], row["lang"]


def multi(stat):
    desc = json.loads((META / "eurovoc.json").read_text())
    domain_ids = {str(number) for number in range(100142, 100163)}
    with tarfile.open(RAW / "multi-0.tar.gz", "r|gz") as archive:
        for member in archive:
            if member.name.split("/")[-1] != "train.jsonl":
                continue
            for line in archive.extractfile(member):
                row = json.loads(line)
                stat["lidas"] += 1
                celex = row["celex_id"]
                text = row["text"]
                labels = set(map(str, row["eurovoc_concepts"]["level_1"]))
                # Closed world: one positive EuroVoc domain against non-annotated alternatives.
                language = "pt" if int(digest(celex)[:4], 16) % 4 == 0 and text.get("pt") else "en"
                main_act = re.fullmatch(r"3\d{4}[LRD]\d{4}", celex)
                if not main_act or not text.get(language) or not labels:
                    stat["escopo"] += 1
                    continue
                positive = sorted(labels & domain_ids)
                if not positive:
                    stat["sem_descritor"] += 1
                    continue
                answer = min(positive, key=lambda key: digest(f"{celex}:{key}"))
                others = sorted(domain_ids - labels, key=lambda key: digest(f"{celex}:{key}"))[:3]
                selected = [answer, *others]
                choices = {i: desc[i].get(language, "") for i in selected}
                question = ("Qual categoria EuroVoc corresponde a este ato?" if language == "pt"
                            else "Which EuroVoc domain is assigned to this legal act?")
                yield celex, celex, answer, text[language], question, choices, answer, "CC-BY-4.0", language
            return


def main(name):
    revision = json.loads((META / f"{name}.json").read_text())["sha"]
    tokenizer = Tokenizer.from_file(str(RAW / "qwen35-2b-tokenizer.json"))
    totals = Counter()
    categories = Counter()
    locales = Counter()
    seen = set()
    roots = Counter()
    pending = []

    def flush(output):
        serialized = [render(r["id"], r["state"], r["questions"]["decision"]["instructions"],
                             r["questions"]["decision"]["criteria"], r["gold"]["decision"]["label"]) for r in pending]
        for row, encoded in zip(pending, tokenizer.encode_batch(serialized, add_special_tokens=True), strict=True):
            length = len(encoded.ids)
            if length > 4096:
                totals["comprimento"] += 1
                continue
            if categories[row["category"]] + length > (4_000_000 if name == "multi" else 3_000_000):
                totals["limite_categoria"] += 1
                continue
            if name == "multi" and totals["tokens"] + length > 28_000_000:
                totals["limite_fonte"] += 1
                continue
            row["tokens"] = length
            categories[row["category"]] += length
            locales[row["lang"]] += length
            totals["tokens"] += length
            totals["decisoes"] += 1
            totals[f"tokens_{'curtos' if length <= 512 else 'medios' if length <= 2048 else 'longos'}"] += length
            output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        pending.clear()

    reader = {"sn92": sn92, "multi": multi}[name]
    with gzip.open(OUT / f"{name}.jsonl.gz", "wt", compresslevel=1) as output:
        for uid, root, category, state, question, choices, answer, licence, lang in reader(totals):
            if (not 2 <= len(choices) <= 20 or answer not in choices or not all(choices.values()) or SENSITIVE.search(state)
                    or SENSITIVE.search(question) or any(SENSITIVE.search(text) for text in choices.values())):
                totals["texto_ou_gabarito"] += 1
                continue
            key = digest(norm(state) + "\n" + norm(question))
            if key in seen or roots[root] >= (2 if name == "sn92" else 1):
                totals["duplicadas_ou_grupo"] += 1
                continue
            seen.add(key)
            roots[root] += 1
            pending.append({"id": digest(f"{name}:{uid}"), "source": name, "source_revision": revision, "source_id": uid,
                            "group": root, "category": category, "license": licence, "lang": lang, "state": state,
                            "questions": {"decision": {"type": "choice", "instructions": question, "criteria": choices}},
                            "gold": {"decision": {"label": answer}}})
            if len(pending) >= 256:
                flush(output)
        flush(output)
    report = {"revisao": revision, "totais": dict(totals), "tokens_por_categoria": dict(categories), "tokens_por_idioma": dict(locales)}
    (OUT / f"{name}-contagem.json").write_text(json.dumps(report, indent=2))
    print(name, json.dumps(report))


if __name__ == "__main__":
    main(sys.argv[1])
