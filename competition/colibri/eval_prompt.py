"""A label-blind typed decision interface shared by Qwen and its Colibri adapters."""
from hashlib import sha256
from itertools import product
import json
from string import ascii_uppercase


def markers(single_token):
    alphabet=list(ascii_uppercase)
    more=("".join(chars) for chars in product(ascii_uppercase,repeat=2))
    codes=[]
    seen=set()
    for label in alphabet+list(more):
        ids=single_token(" "+label)
        if len(ids)==1 and ids[0] not in seen:
            codes.append((label,ids[0]));seen.add(ids[0])
    if [c[0] for c in codes[:26]]!=alphabet or len(codes)<151:
        raise ValueError("Insufficient distinct choice codes")
    return codes


def render_state(state):
    return state if isinstance(state,str) else json.dumps(state,ensure_ascii=False,sort_keys=True)


def canonical_question(question):
    q=dict(question)
    if q["type"]=="boolean":q["type"]="noul"
    q["instructions"]=render_state(q["instructions"])
    if q["type"]=="noul":
        supplied=q.get("criteria") or {}
        q["criteria"]={k:supplied.get(k) or k for k in ("false","true")}
    return q


def decision(state_key, question, codes):
    question=canonical_question(question)
    kind=question["type"]
    criteria=question.get("criteria",{})
    if kind=="noul":
        criteria={k:criteria.get(k) or k for k in ("false","true")}
    elif kind=="score":
        if isinstance(criteria,list):criteria={str(i):v for i,v in enumerate(criteria)}
    elif kind!="choice":
        raise ValueError(f"Unsupported decision type {kind}")
    if not 2 <= len(criteria) <= len(codes):
        raise ValueError(f"Cannot express {len(criteria)} legal choices")
    task=render_state(question["instructions"])
    h=sha256((state_key+"\n"+task).encode()).digest()
    keys=sorted(criteria,key=lambda k:sha256(h+k.encode()).digest())
    lines=[f"{code[0]}. {render_state(criteria[k] or k)}" for k,code in zip(keys,codes)]
    return "\n\nQuestion: "+task+"\n"+"\n".join(lines)+"\nAnswer:",keys


def state_prefix(state):
    return "Choose one letter using the information provided.\n\nContext:\n"+render_state(state)
