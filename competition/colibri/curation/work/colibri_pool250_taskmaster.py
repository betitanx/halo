"""Convert annotated Taskmaster turns to state-dependent decisions."""
from collections import Counter
import gzip
import json
import re

from tokenizers import Tokenizer

from colibri_pool250_build import META, OUT, RAW, SENSITIVE, digest, norm, render


def labels(turn):
    return {label["name"] for segment in turn.get("segments", []) for label in segment.get("annotations", [])
            if label.get("name") and len(segment.get("text", "").split()) <= 20}


def main():
    revision = json.loads((META / "taskmaster-tree.json").read_text())["sha"]
    tokenizer = Tokenizer.from_file(str(RAW / "qwen35-2b-tokenizer.json"))
    official_training = {line.split(",")[0] for line in (META / "tm1-train.csv").read_text().splitlines()}
    seen = set()
    stats = Counter()
    length_by_edition = Counter()
    pending = []

    def flush(output):
        texts = [render(r["id"], r["state"], r["questions"]["decision"]["instructions"], r["questions"]["decision"]["criteria"],
                        r["gold"]["decision"]["label"]) for r in pending]
        for row, encoded in zip(pending, tokenizer.encode_batch(texts, add_special_tokens=True), strict=True):
            length = len(encoded.ids)
            if length > 2048:
                stats["comprimento"] += 1
                continue
            edition = row["edition"]
            length_by_edition[edition] += length
            stats["decisoes"] += 1
            stats["tokens"] += length
            stats[f"tokens_{'curtos' if length <= 512 else 'medios'}"] += length
            row["tokens"] = length
            output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        pending.clear()

    with gzip.open(OUT / "taskmaster.jsonl.gz", "wt", compresslevel=1) as output:
        for file in sorted(RAW.glob("tm-TM-*.json")):
            if "woz" in file.name:
                continue
            edition = file.name.split("_", 1)[0].removeprefix("tm-")
            episodes = json.loads(file.read_text())
            domain = Counter(label for episode in episodes for turn in episode["utterances"] if turn["speaker"].lower() == "user"
                             for label in labels(turn))
            catalog = [key for key, count in domain.most_common() if count >= 15 and "unsafe" not in key]
            for row in episodes:
                stats["lidas"] += 1
                episode = row["conversation_id"]
                if (edition.startswith("TM-1") and episode not in official_training) or (not edition.startswith("TM-1") and
                                                                                         int(digest(episode)[:4], 16) % 20 == 0):
                    stats["reserva_de_episodio"] += 1
                    continue
                variants = []
                prefix = []
                for turn in row["utterances"]:
                    speaker = turn["speaker"].lower()
                    utterance = turn["text"].strip()
                    prefix.append(f"{speaker.capitalize()}: {utterance}")
                    annotated = labels(turn)
                    if speaker == "user" and len(prefix) >= 3 and len(annotated) == 1:
                        label = next(iter(annotated))
                        if label not in {choice[0] for choice in variants} and label in catalog:
                            variants.append((label, len(prefix), utterance, "\n".join(prefix[-8:])))
                # Use different slot labels and at most two decisions per dialogue.
                for target, index, request, state in sorted(variants, key=lambda v: digest(f"{episode}:{v[0]}"))[:2]:
                    decision = digest(f"{episode}:{index}:{target}")
                    if len(norm(request).split()) < 4 or SENSITIVE.search(state):
                        stats["texto_ou_gabarito"] += 1
                        continue
                    others = sorted(set(catalog) - {target}, key=lambda label: digest(f"{decision}:{label}"))[:3]
                    choices = {label: re.sub(r"[._-]", " ", label) for label in [target, *others]}
                    if len(choices) != 4 or len(set(choices.values())) != 4:
                        stats["texto_ou_gabarito"] += 1
                        continue
                    key = digest(norm(request) + "|" + target)
                    if key in seen:
                        stats["duplicadas_ou_grupo"] += 1
                        continue
                    seen.add(key)
                    pending.append({"id": decision, "source": "taskmaster", "group": episode, "edition": edition,
                                    "source_revision": revision, "license": "CC-BY-4.0", "source_id": f"{episode}:{index}",
                                    "state": state, "questions": {"decision": {"type": "choice",
                                    "instructions": "Which information category is the user providing in the final turn?",
                                    "criteria": choices}}, "gold": {"decision": {"label": target}}})
                    if len(pending) >= 512:
                        flush(output)
        flush(output)
    data = {"revisao": revision, "totais": dict(stats), "tokens_por_edicao": dict(length_by_edition)}
    (OUT / "taskmaster-contagem.json").write_text(json.dumps(data, indent=2))
    print(data)


if __name__ == "__main__":
    main()
