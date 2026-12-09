"""Cross-check native evidence labels and bind option masks to the frozen ordered corpus."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq

RULES={
    "wanli":{"entailment":"Entailed","contradiction":"Contradicted","neutral":"Undetermined"},
    "vitaminc":{"supports":"Supported","refutes":"Refuted","notenoughinfo":"Insufficient evidence"},
}
FROZEN="5ac7349240a4090cd6cafb3ae5a6ab54923539ced0bae02100130853174814e8"


def main():
    p=argparse.ArgumentParser()
    for arg in ("pool","wanli","vitaminc","out"):p.add_argument("--"+arg,type=Path,required=True)
    args=p.parse_args()
    with args.pool.open("rb") as f:
        import hashlib
        if hashlib.file_digest(f,"sha256").hexdigest()!=FROZEN:raise ValueError("Pool version")
    labels={}
    for src,(id_key,label_key) in {"wanli":("id","gold"),"vitaminc":("unique_id","label")}.items():
        by_id={}
        for b in pq.ParquetFile(getattr(args,src)).iter_batches(columns=[id_key,label_key]):
            for i,v in zip(*(c.to_pylist() for c in b.columns),strict=True):
                label=re.sub("[^a-z]","",v.lower())
                if str(i) in by_id and by_id[str(i)]!=label:raise ValueError("Conflicting raw annotations")
                by_id[str(i)]=label
        labels[src]=by_id
    pool=pq.ParquetFile(args.pool);mask=np.zeros(pool.metadata.num_rows,dtype=np.uint8)
    offset=0;counts=Counter();order=sha256()
    for b in pool.iter_batches(columns=["id","source","source_id","prompt","gold_option"],batch_size=2048):
        for rid,src,uid,prompt,gold in zip(*(x.to_pylist() for x in b.columns),strict=True):
            order.update((rid+"\n").encode())
            if src in RULES:
                label=labels[src][uid];vocab=RULES[src]
                choices=re.findall(r"\n[A-Z]\. ([^\n]+)",prompt.rsplit("\n\nQuestion:",1)[-1])
                if len(choices)!=3 or set(choices)!=set(vocab.values()) or choices[gold]!=vocab[label]:
                    raise ValueError(f"Source / tokenized target disagreement {src} {rid}")
                # On inadequate evidence, both categorical assertions are incompatible. Otherwise only the opposite is.
                positive,negative,undetermined=vocab.values()
                banned={positive,negative}-{choices[gold]}
                for j,opt in enumerate(choices):
                    if opt in banned:mask[offset]|=1<<j
                if mask[offset] & (1<<gold) or mask[offset].item().bit_count()!=(2 if choices[gold]==undetermined else 1):
                    raise ValueError(rid)
                counts[f"{src}/{label}"]+=1
            offset+=1
    if offset!=888200 or order.hexdigest()!="24fae717e92720cfad66ee085d99faac9e38936273cfb63f7fa56c6457b75bf1":raise ValueError("Row order")
    args.out.parent.mkdir(parents=True,exist_ok=True);np.save(args.out,mask,allow_pickle=False)
    proof={"pool_sha256":FROZEN,"file_sha256":sha256(args.out.read_bytes()).hexdigest(),"ordered_ids_sha256":order.hexdigest(),
           "annotated_rows":int((mask!=0).sum()),"unannotated_rows":int((mask==0).sum()),"by_native_gold":dict(counts),
           "gold_exclusions":0,"weight":0.20,"rule":"ban the two decisive assertions on neutral or insufficient evidence, or only the opposite decisive assertion when support/refutation is labeled; other rows carry zero penalty"}
    args.out.with_suffix(".json").write_text(json.dumps(proof,indent=2)+"\n")
    print(json.dumps(proof))


if __name__=="__main__":main()
