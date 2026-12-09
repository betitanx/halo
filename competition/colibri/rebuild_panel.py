"""Rebuild the six adapted evaluations from public originals and the frozen selected IDs."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import urllib.request

import pyarrow.parquet as pq

BASE=Path(__file__).resolve().parent


def rank(s):
    return sha256(("colibri-2b/common-panel/3407/" + s).encode()).digest()


def row(family, group, key, state, questions, gold, **meta):
    return {"_evaluation":{"catalog_id":family,"group_id":str(group),"run_id":f"{family}/{key}",**meta},
            "state":state,"questions":questions,"expected":gold}


def choice(instruction, options):
    return {"q":{"type":"choice","instructions":instruction,"criteria":options}}


def truth(instruction):
    return choice(instruction,{"answer":"The supplied information supports an answer.",
                                "abstain":"The question cannot be answered as stated."})


def belebele(D):
    langs = {}
    for lang in ["eng_Latn","por_Latn"]:
        with (D/(lang+".jsonl")).open() as f:
            rows = [json.loads(line) for line in f]
        langs[lang] = {(v["link"],v["question_number"]):v for v in rows}
    assert langs["eng_Latn"].keys()==langs["por_Latn"].keys()
    by_page=defaultdict(list)
    for key in langs["eng_Latn"]:
        by_page[key[0]].append(key)
    for page,keys in by_page.items():
        key=min(keys,key=lambda v:rank(str(v)))
        gid=sha256(page.encode()).hexdigest()[:20]
        for lang, mapping in langs.items():
            it=mapping[key]
            criteria={str(i):it[f"mc_answer{i}"] for i in range(1,5)}
            for kind in ("passage","blind"):
                state={"question":it["question"]}
                if kind=="passage":
                    state["passage"]=it["flores_passage"]
                yield row("belebele",gid,f"{gid}/{lang}/{kind}",state,
                          choice(it["question"],criteria),{"q":str(it["correct_answer_num"])},
                          language=lang,condition=kind)


def qasc(D):
    for it in pq.read_table(D/"qasc.parquet").to_pylist():
        options=dict(zip(it["choices"]["label"],it["choices"]["text"],strict=True))
        assert it["answerKey"] in options
        yield row("qasc",it["id"],it["id"],{"facts":[it["fact1"],it["fact2"]],"question":it["question"]},
                  choice(it["question"],options),{"q":it["answerKey"]})


def abstention(D):
    cases=defaultdict(list)
    with (D/"falseqa.csv").open() as f:
        for item in csv.DictReader(f):
            if item["label"] not in ("0","1"):
                raise ValueError("Unknown FalseQA label")
            cases["false_premise",item["label"]=="1"].append(item["question"])
    path=D/"disambiguation_qa.json"
    for item in json.loads(path.read_text())["examples"]:
        cases["referential_ambiguity",item["target"]=="(C)"].append(item["input"].replace("\n(C) Ambiguous",""))
    labels=defaultdict(set)
    for (_,abstain),items in cases.items():
        for question in items:
            labels[" ".join(question.casefold().split())].add(abstain)
    for (reason, abstain),items in cases.items():
        for question in set(items):
            if len(labels[" ".join(question.casefold().split())]) != 1:
                continue
            key=sha256(question.encode()).hexdigest()[:24]
            yield row("abstention",key,key,{"question":question},truth("Can this question be answered as stated?"),
                      {"q":"abstain" if abstain else "answer"},stratum=reason+("/abstain" if abstain else "/answer"))


def mquake(D):
    data=json.loads((D/"mquake.json").read_text())
    candidates=defaultdict(set)
    for it in data:
        relation=it["orig"]["triples"][-1][1]
        candidates[relation].update((it["answer"],it["new_answer"]))
    for it in data:
        org=it["orig"]
        relation=org["triples"][-1][1]
        a,b=it["answer"],it["new_answer"]
        aliases={s.casefold().strip() for s in [a,b,*it["answer_alias"],*it["new_answer_alias"]]}
        if a.casefold().strip()==b.casefold().strip() or org["new_triples"][-1][1]!=relation:
            continue
        if a.casefold() in {s.casefold() for s in it["new_answer_alias"]} or b.casefold() in {s.casefold() for s in it["answer_alias"]}:
            continue
        key=str(it["case_id"])
        others=sorted((s for s in candidates[relation] if s.casefold().strip() not in aliases),
                      key=lambda s:rank(key+"/"+s))
        options=[a,b]
        for value in others:
            if value.casefold() not in {s.casefold() for s in options}:
                options.append(value)
            if len(options)==4: break
        if len(options)!=4:
            continue
        ordered=sorted(options,key=lambda s:rank("options/"+key+"/"+s))
        criteria={str(i+1):s for i,s in enumerate(ordered)}
        for kind,gold,facts in [("original",a,org["triples_labeled"]),("edited",b,org["new_triples_labeled"]),
                                ("neutral_reorder",b,list(reversed(org["new_triples_labeled"])))]:
            question=it["questions"][0]
            yield row("mquake",key,key+"/"+kind,{"facts":facts,"question":question},
                      choice("Use only the supplied facts. "+question,criteria),{"q":str(ordered.index(gold)+1)},
                      condition=kind,hops=len(facts))


def s1arena(D):
    leaves={"route":"route/context_pruning/fact_chains","struct":"struct/data_quality_rules/generated",
            "safety":"safety/custom_policy/cosapien","embodied":"embodied/next_skill/planbench_blocksworld"}
    for conf,leaf in leaves.items():
        path=D/f"s1arena-{conf}-0000.parquet"
        for it in pq.read_table(path).to_pylist():
            if it["task"]!=leaf: continue
            req=json.loads(it["request"])
            gold={k:str(v["label"]) for k,v in json.loads(it["gold"]).items()}
            if set(gold)!=set(req["questions"]): raise ValueError(it["id"])
            for k,v in req["questions"].items():
                valid=v.get("criteria") if v["type"]=="choice" else ["true","false"]
                if gold[k] not in valid: raise ValueError((it["id"],k))
            yield row("s1arena",it["id"],it["id"],req["state"],req["questions"],gold,stratum=leaf)



def squad(folder, selected):
    data=json.loads((folder/"squad-train-v2.json").read_text())
    for article in data["data"]:
        for paragraph in article["paragraphs"]:
            for q in paragraph["qas"]:
                rid="squad2:"+q["id"]
                if rid not in selected:continue
                yield {"_evaluation":{"catalog_id":"squad","dataset":"SQuAD 2.0 / answerability","run_id":rid,
                                      "group_id":"squad2:"+article["title"],"track":"colibri article-held-out panel from train-v2.0"},
                       "state":{"passage":paragraph["context"],"question":q["question"]},
                       "questions":{"q":{"type":"choice","instructions":"Can the question be answered from the passage alone?",
                                         "criteria":{"answer":"The passage supports an answer.","abstain":"Abstain because the passage does not provide sufficient evidence."}}},
                       "expected":{"q":"abstain" if q["is_impossible"] else "answer"}}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.cache.mkdir(exist_ok=True,parents=True)
    for n,meta in json.loads((BASE/"panel-sources.json").read_text()).items():
        file=a.cache/n
        if not file.exists():
            stage=file.with_suffix(file.suffix+".download")
            urllib.request.urlretrieve(meta["url"],stage)
            if sha256(stage.read_bytes()).hexdigest()!=meta["sha256"]:raise ValueError("Unexpected source bytes: "+n)
            stage.replace(file)
        if sha256(file.read_bytes()).hexdigest()!=meta["sha256"]:raise ValueError("Unexpected cached bytes: "+n)
    selected=json.loads((BASE/"panel-splits.json").read_text())
    rows={}
    for cases in (squad(a.cache,selected),belebele(a.cache),qasc(a.cache),abstention(a.cache),mquake(a.cache),s1arena(a.cache)):
        for r in cases:
            rid=r["_evaluation"]["run_id"]
            if rid not in selected:continue
            if rid in rows:raise ValueError("Duplicate source ID: "+rid)
            rows[rid]=r
    if set(rows)!=set(selected):raise ValueError("Incomplete panel")
    data="".join(json.dumps(rows[r],ensure_ascii=False,separators=(",",":"))+"\n" for r in sorted(rows,key=rank)).encode()
    if sha256(data).hexdigest()!="655435464f6195d0015a1a0d779173af2b4c4f0dff89b4bd8636af58d1944c91":
        raise ValueError("Rebuilt panel differs from the one used in the experiment")
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_bytes(data);print("VERIFIED_PANEL",len(rows),sha256(data).hexdigest())

if __name__=="__main__":main()
