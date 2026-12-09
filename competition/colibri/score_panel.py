"""Score frozen scenario splits locally. The final reserve requires an explicit flag."""
import argparse
import gzip
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        yield from (json.loads(line) for line in stream)


def logits_by_uid(folder):
    items = {}
    for part in sorted(folder.glob("block-*.parquet")):
        for batch in pq.ParquetFile(part).iter_batches(batch_size=4096):
            for row in batch.to_pylist():
                uid = row["uid"].hex()
                if uid in items:
                    raise ValueError("Repeated output field")
                items[uid] = np.asarray(row["logits"], dtype=np.float64)
    return items


def fields(panel, mapping, assignments, folder, requested):
    proof = json.loads((folder/"complete.json").read_text())
    native = (folder/"predictions.jsonl").exists()
    if native:
        results = {}
        for r in lines(folder/"predictions.jsonl"):
            if r["run_id"] in results:
                raise ValueError("Repeated prediction")
            results[r["run_id"]] = r
        if len(results) != proof["requests"]:
            raise ValueError("Missing native predictions")
    else:
        results = logits_by_uid(folder)
        if len(results) != proof["fields"]:
            raise ValueError("Packed coverage mismatch")
    scored = []
    for row, guide in zip(lines(panel), lines(mapping), strict=True):
        m = row["_evaluation"]
        rid = m["run_id"]
        if guide["run_id"] != rid:
            raise ValueError("Order mismatch")
        if assignments[rid] not in requested:
            continue
        for name, (uid, kind, keys) in guide["questions"].items():
            expected = row["expected"][name]
            if native:
                probs = results[rid]["probabilities"][name]
                if set(keys) != set(probs) or not np.isclose(sum(probs.values()), 1, atol=.01):
                    raise ValueError("Invalid native distribution")
                x = np.log(np.maximum(1e-15, [probs[k] for k in keys]))
            else:
                x = results[uid]
            if len(x) != len(keys) or not np.isfinite(x).all():
                raise ValueError("Invalid packed logits")
            scored.append(dict(meta=m, split=assignments[rid], key=name, keys=keys, gold=keys.index(expected),
                               logits=x, predicted=keys[int(np.argmax(x))], hit=keys[int(np.argmax(x))] == expected))
    return scored


def stats(rows, temp):
    actual = defaultdict(list)
    losses, briers = [], []
    for r in rows:
        x = r["logits"] / temp
        logp = x - logsumexp(x)
        py = np.exp(logp)
        target = r["gold"]
        losses.append(-float(logp[target]))
        briers.append(float(py@py-2*py[target]+1))
        actual[r["meta"]["run_id"]].append(r["hit"])
    return {"requests": len(actual), "fields": len(rows),
            "accuracy": float(np.mean([r["hit"] for r in rows])),
            "case_exact": float(np.mean([all(v) for v in actual.values()])),
            "nll": float(np.mean(losses)), "brier_multiclass": float(np.mean(briers))}


def confidence_gate(rows, temperature):
    accepted = correct = 0
    for row in rows:
        scaled = row["logits"] / temperature
        probability = 1.0 / np.exp(scaled - np.max(scaled)).sum()
        if probability >= 0.90:
            accepted += 1
            correct += int(row["hit"])
    return {"fields": len(rows), "accepted": accepted, "correct": correct,
            "coverage": accepted / len(rows), "accuracy_if_accepted": correct / accepted if accepted else None}


def abstention(rows):
    answerable = [r for r in rows if r["keys"][r["gold"]] == "answer"]
    unanswerable = [r for r in rows if r["keys"][r["gold"]] == "abstain"]
    def margin(r):
        return float(r["logits"][r["keys"].index("answer")] - r["logits"][r["keys"].index("abstain")])
    # Resolve tied confidence without labels. Coverage counts actual requests answered.
    ordered = sorted(rows, key=lambda r: (-margin(r), sha256(r["meta"]["run_id"].encode()).hexdigest()))
    selected = ordered[:round(.5*len(rows))]
    return {"unanswerable":len(unanswerable), "answerable":len(answerable),
            "false_answer_given_unanswerable": float(np.mean([r["predicted"]=="answer" for r in unanswerable])),
            "false_abstain_given_answerable": float(np.mean([r["predicted"]=="abstain" for r in answerable])),
            "answered_at_half_coverage":len(selected), "achieved_coverage":len(selected)/len(rows),
            "risk_at_half_coverage":float(np.mean([r["keys"][r["gold"]]=="abstain" for r in selected]))}


def paired_conditions(rows, catalog):
    scenarios = defaultdict(dict)
    for r in rows:
        m=r["meta"]
        key=(m.get("language",""),m["condition"])
        scenarios[m["group_id"]][key] = r
    values = list(scenarios.values())
    if catalog=="mquake":
        return {"groups":len(values), "both_original_and_edit_correct":float(np.mean([
                    v["","original"]["hit"] and v["","edited"]["hit"] for v in values])),
                "reordering_preserves_prediction":float(np.mean([
                    v["","edited"]["predicted"]==v["","neutral_reorder"]["predicted"] for v in values]))}
    return {"groups":len(values), "cross_language_agreement_with_passage":float(np.mean([
                v["eng_Latn","passage"]["predicted"]==v["por_Latn","passage"]["predicted"] for v in values])),
            "accuracy_gain_from_passage":{lang:float(np.mean([int(v[lang,"passage"]["hit"])-int(v[lang,"blind"]["hit"]) for v in values]))
                                          for lang in ("eng_Latn","por_Latn")}}


def main():
    p=argparse.ArgumentParser()
    for name in ("panel","mapping","splits","result","out"):
        p.add_argument("--"+name, required=True,type=Path)
    p.add_argument("--reserve", action="store_true")
    args=p.parse_args()
    assignments=json.loads(args.splits.read_text())
    split="reserve" if args.reserve else "dev"
    data=fields(args.panel,args.mapping,assignments,args.result,{"cal",split})
    cal=[r for r in data if r["split"]=="cal"]
    sample=[r for r in data if r["split"]==split]
    nll=lambda t: sum(logsumexp(r["logits"]/t)-r["logits"][r["gold"]]/t for r in cal)/len(cal)
    fit=minimize_scalar(nll,method="bounded",bounds=(.25,4.0),options={"xatol":1e-5})
    if not fit.success:raise ValueError("Temperature fitting failed")
    temp=float(fit.x)
    report={"split":split,"calibration_requests":len({r["meta"]["run_id"] for r in cal}),
            "temperature_on_cal":temp,"overall_raw":stats(sample,1.),"overall_calibrated":stats(sample,temp),"tasks":{}}
    by_task=defaultdict(list)
    for r in sample:by_task[r["meta"]["catalog_id"]].append(r)
    for task,rows in sorted(by_task.items()):
        entry={"raw":stats(rows,1.),"calibrated":stats(rows,temp)}
        if task in ("squad","abstention"):entry["answerability"]=abstention(rows)
        if task in ("mquake","belebele"):entry["paired"]=paired_conditions(rows,task)
        subsets=defaultdict(list)
        for row in rows:
            m=row["meta"]
            sub="/".join(str(m[k]) for k in ("stratum","language","condition") if k in m)
            if sub:subsets[sub].append(row)
        if subsets:entry["subgroup_accuracy"]={k:stats(v,1.)["accuracy"] for k,v in sorted(subsets.items())}
        report["tasks"][task]=entry
    if len(by_task)!=6 or report["overall_raw"]["requests"]!={"dev":707,"reserve":1184}[split] or report["calibration_requests"]!=477:
        raise ValueError("Panel split coverage mismatch")
    report["macro_task_accuracy"]=float(np.mean([e["raw"]["accuracy"] for e in report["tasks"].values()]))
    report["macro_task_brier"]=float(np.mean([e["calibrated"]["brier_multiclass"] for e in report["tasks"].values()]))
    report["macro_answerability_risk_at_half_coverage"]=float(np.mean([report["tasks"][t]["answerability"]["risk_at_half_coverage"] for t in ("squad","abstention")]))
    # Nadia-1.5 section 6.6 used a fixed 0.90 threshold. This is a diagnostic on individual fields.
    def gates(rows):
        return {"raw": confidence_gate(rows, 1.), "calibrated": confidence_gate(rows, temp)}
    report["confidence_0_90"] = {"threshold": 0.90, "unit": "decision field",
                                 "calibration_split": gates(cal), "evaluation_split": gates(sample),
                                 "by_task": {name: gates(rows) for name, rows in sorted(by_task.items())}}
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(args.result.name, split, "macro", round(report["macro_task_accuracy"],4),"T",round(temp,3))

if __name__=="__main__":
    main()
