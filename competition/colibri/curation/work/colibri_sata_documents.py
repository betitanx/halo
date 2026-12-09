"""Exclude cited EU acts and English source passages shared with SATA in any training language."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
import tarfile
import ahocorasick

D = Path(__file__).resolve().parent
A = D / "colibri-public-rebuild"
words = re.compile(r"\w+")
number = re.compile(r"\b(\d{1,4})\s*/\s*(\d{1,4})\b")
direct = re.compile(r"\b3(?:19|20)\d\d[DLR]\d{4}\b", re.I)


def identifiers(text):
    result = {v.upper() for v in direct.findall(text)}
    for ab in number.findall(text):
        for year, seq in (ab, ab[::-1]):
            y, n = int(year), int(seq)
            if len(year) == 2:
                y += 1900 if y >= 50 else 2000
            if 1950 <= y <= 2026 and 0 < n < 10000:
                result.update(f"3{y}{t}{n:04}" for t in "DLR")
    return result


def main():
    docs = set()
    with gzip.open(A / "audit-inputs/public-1.jsonl.gz", "rt") as f:
        for line in f:
            row = json.loads(line)
            if str(row["_evaluation"]["catalog_id"]) == "33":
                para = row["state"]["paragraph"]
                if isinstance(para, str):
                    docs.add(para)
    citations = set()
    anchors = defaultdict(set)
    for i, doc in enumerate(sorted(docs)):
        citations.update(identifiers(doc))
        tokens = words.findall(doc.casefold())
        if len(tokens) < 12:
            continue
        for j in {round((len(tokens)-12)*k/24) for k in range(25)}:
            anchors[" ".join(tokens[j:j+12])].add(i)
    ac = ahocorasick.Automaton()
    for anchor, members in anchors.items():
        if len(members) <= 3:
            ac.add_word(" "+anchor+" ", tuple(members))
    ac.make_automaton()
    detected = {}
    with tarfile.open(D / "colibri-250-raw/multi-0.tar.gz", "r|gz") as archive:
        for member in archive:
            if member.name.split("/")[-1] != "train.jsonl":
                continue
            for line in archive.extractfile(member):
                row = json.loads(line)
                uid = row["celex_id"]
                if uid in citations:
                    detected[uid] = "legal citation"
                    continue
                en = row["text"].get("en") or ""
                s = " "+" ".join(words.findall(en.casefold()))+" "
                counts = Counter()
                for _, matches in ac.iter(s):
                    counts.update(matches)
                if max(counts.values(), default=0) >= 3:
                    detected[uid] = "three rare 12-word anchors of a single evaluation passage"
            break
    if not detected: raise ValueError("No EU acts found")
    (A / "sata-excluded-celex.json").write_text(json.dumps(detected,sort_keys=True)+"\n")
    print(len(docs),len(detected),Counter(detected.values()),flush=True)


if __name__ == "__main__":
    main()
