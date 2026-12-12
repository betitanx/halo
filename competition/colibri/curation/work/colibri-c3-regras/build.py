"""Freeze the 2B continuation epoch, evaluation families and native Halo tensors."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from heldout import records as holdout
from policies import COUNTS, digest, make_group

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
OUT=WORK.parent/"outputs"
DEST=OUT/"colibri-c3"
C1=OUT/"colibri-continuacao-public-03"
C2=OUT/"colibri-c2-pool"
sys.path.insert(0,str(C1/"R03"))
from eval_prompt import state_prefix,markers,decision

SOURCES={"C1":C1/"decisoes-passagem-unica.jsonl.gz","C2":C2/"decisoes.jsonl.gz"}
QUOTAS={("C1","mintaka","pt-BR"):1200,("C2","clinc150_oos","pt-BR"):800,
        ("C2","winogrande_xl","en"):900,("C1","bank","en"):400,("C1","mtop","en"):400,("C1","ruletaker","en"):300}
TOKENIZER=WORK/"colibri-public-rebuild/position-probe/base/tokenizer.json"
SUITE=WORK/"colibri-public-rebuild/suite-0.3"

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def read(p):return json.loads(p.read_bytes())

def write(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+"\n")

def rows(p):
    with gzip.open(p,"rt") as f:
        for line in f:yield json.loads(line)

def store_rows(p,items):
    with gzip.GzipFile(str(p),"wb",mtime=0) as f:
        for item in items:f.write((json.dumps(item,ensure_ascii=False,separators=(",",":"))+"\n").encode())

def normalized(text):
    return " ".join(re.findall(r"\w+",unicodedata.normalize("NFKC",text).casefold()))

def leaves(obj):
    if isinstance(obj,str):yield obj
    elif isinstance(obj,list):
        for item in obj:yield from leaves(item)
    elif isinstance(obj,dict):
        for item in obj.values():yield from leaves(item)

def eval_index():
    # Only keep short/long texts that could contain a sampled retention utterance.
    # Build the pattern automaton from the retention candidates to avoid indexing the entire public archive.
    from ahocorasick import Automaton
    records=defaultdict(list)
    for stage,path in SOURCES.items():
        for r in rows(path):
            k=(stage,r['source'],r['language'])
            if k in QUOTAS:
                state=normalized(r['state'])
                if len(state)>=12 and len(state.split())>=3:records[k].append((digest('retention-c3/'+r['id']),state,r))
    patterns=Automaton()
    for k in QUOTAS:
        records[k]=sorted(records[k],key=lambda x:x[0])[:3*QUOTAS[k]]
        for _,state,r in records[k]:
            vals=state.split()
            fragments={" ".join(vals[i:i+13]) for i in range(len(vals)-12)} if len(vals)>=13 else {state}
            # Several candidates can contain the same phrase. Remove all of them on a match.
            for part in fragments:
                p=" "+part+" "
                old=patterns.get(p,[]);old.append(r["id"]);patterns.add_word(p,old)
    patterns.make_automaton()
    blocked=set();counts={}; hashes={}
    for name in ["selected-rows.jsonl.gz","added-rows.jsonl.gz","gsm8k-rows.jsonl.gz"]:
        path=SUITE/name
        hashes[name]=sha(path);n=0
        for r in rows(path):
            n+=1
            for text in leaves([r["state"],r["questions"]]):
                for _,hits in patterns.iter(" "+normalized(text)+" "):blocked.update(hits)
        counts[name]=n
    chosen=[];seen=set();gids=set()
    for (stage,src,lang),count in QUOTAS.items():
        picks=[]
        for _,state,r in records[(stage,src,lang)]:
            g=(stage,src,r["group"])
            if r["id"] in blocked or state in seen or g in gids:continue
            q=r["questions"]["q"]
            if q["type"]!="choice" or not 2<=len(q["criteria"])<=151:continue
            r=dict(r,retention_stage=stage)
            picks.append(r);seen.add(state);gids.add(g)
            if len(picks)==count:break
        if len(picks)!=count:raise ValueError((stage,src,len(picks),count))
        chosen.extend(picks)
    return chosen,dict(screened_public_files=counts,archive_hashes=hashes,flagged_candidates=len(blocked),sampled_candidates=sum(map(len,records.values())))

class Encoder:
    def __init__(self):
        self.tok=Tokenizer.from_file(str(TOKENIZER))
        self.codes=markers(lambda s:self.tok.encode(s,add_special_tokens=False).ids)

    def encode(self,items):
        out=[]
        for i in range(0,len(items),256):
            prompts=[];records=[]
            for r in items[i:i+256]:
                q=r["questions"]["q"]
                prefix=state_prefix(r["state"])
                tail,keys=decision(hashlib.sha256(prefix.encode()).hexdigest(),q,self.codes)
                records.append(dict(id=r["id"],gold_option=keys.index(r["expected"]["q"]),candidate_token_ids=[v for _,v in self.codes[:len(keys)]]))
                prompts.append(prefix+tail)
            for record,enc in zip(records,self.tok.encode_batch(prompts,add_special_tokens=False),strict=True):
                record["input_ids"]=enc.ids;record["row_index"]=len(out);out.append(record)
        return out

def main():
    DEST.mkdir(exist_ok=True)
    external=list(holdout())
    store_rows(HERE/"holdout.jsonl.gz",external)
    fresh=[row for category,n in COUNTS.items() for g in range(n) for row in make_group(category,g)]
    retained,audit=eval_index()
    combined=sorted(fresh+retained,key=lambda r:digest("epoch-c3-v1/"+r["id"]))
    assert len(combined)==28000 and len({r["id"] for r in combined})==len(combined)
    assert len({normalized(r["state"]) for r in combined})==len(combined)
    assert len({r["group"] for r in fresh})==6000
    assert not {r["group"] for r in external}&{r["group"] for r in combined}
    enc=Encoder()
    xs=enc.encode(combined); lengths=np.array([len(r["input_ids"]) for r in xs]);assert max(lengths)<=4096
    # Shuffle locally length-matched pairs, preserving stochastic order at the update level.
    order=[]
    for start in range(0,len(combined),512):
        local=sorted(range(start,min(start+512,len(combined))),key=lambda i:(lengths[i],combined[i]["id"]))
        local=[local[j:j+2] for j in range(0,len(local),2)]
        local.sort(key=lambda p:digest("micro/"+combined[p[0]]["id"]))
        order.extend(i for p in local for i in p)
    combined=[combined[i] for i in order];xs=[xs[i] for i in order]
    for i,row in enumerate(xs):row["row_index"]=i
    store_rows(DEST/"decisoes.jsonl.gz",combined)
    pq.write_table(pa.Table.from_pylist(xs),DEST/"R03.parquet",compression="zstd",row_group_size=512)
    enc_file=DEST/"R03.parquet";tar=read(C2/"R03-C2/recibo.json")
    assert all(sha(C2/"R03-C2/final"/k)==v for k,v in tar["weights_sha256"].items())
    total=int(sum(map(int,lengths)))
    protocol=dict(rows=len(combined),scope="continuation",pool_sha256=sha(DEST/"decisoes.jsonl.gz"),ordered_ids_sha256=digest("".join(r["id"]+"\n" for r in combined)),native_input_tokens=total,reference_tokens=total,encoded_file_sha256=sha(enc_file),revision=tar["base_revision"],parent_files=tar["weights_sha256"],long_gold_rows=sum(x["gold_option"]>=26 for x in xs))
    write(DEST/"R03.json",protocol)
    cat=lambda r:r["stratum"] if r["source"]=="colibri_authored" else "retencao"
    quotas=Counter(cat(r) for r in combined);assert list(sorted(quotas.values()))==[4000,4000,8000,12000]
    langs=Counter(r["language"] for r in combined);assert set(langs.values())=={14000}
    tokens_by_family=Counter()
    for r,x in zip(combined,xs,strict=True):tokens_by_family[cat(r)]+=len(x["input_ids"])
    overhead=sum(max(len(xs[i]['input_ids']),len(xs[i+1]['input_ids']))*2 for i in range(0,len(xs),2))-total
    stats=dict(**protocol,new_cases=len(fresh),retained=len(retained),families=quotas,languages=langs,retention_sources={s+"/"+k+"/"+l:v for (s,k,l),v in QUOTAS.items()},tokens_by_family=tokens_by_family,p50_p95_max=np.percentile(lengths,[50,95,100]).tolist(),microbatch_padding_tokens=overhead,tokenizer_sha=sha(TOKENIZER),code_sha={k:sha(HERE/k) for k in ("build.py","policies.py","heldout.py")},retention_input_sha={k:sha(p) for k,p in SOURCES.items()},public_screen=audit,holdout_sha=sha(HERE/"holdout.jsonl.gz"))
    write(DEST/"manifesto.json",stats)
    print(quotas,langs,total,stats['p50_p95_max'],flush=True)

if __name__=="__main__":main()
