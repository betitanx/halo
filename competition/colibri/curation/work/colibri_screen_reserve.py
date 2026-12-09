"""Audit the disjoint set of possible replacement decisions before choosing any of them."""
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import faiss
from model2vec import StaticModel
import numpy as np
import pyarrow.parquet as pq

D=Path(__file__).resolve().parent
A=D/"colibri-public-rebuild"
P=A/"reserve.parquet"
q=pq.ParquetFile(P)
n=q.metadata.num_rows
faiss.omp_set_num_threads(3)
enc=StaticModel.from_pretrained(D/"colibri-semantic-encoder")
index=None
for batch in q.iter_batches(columns=["prompt"],batch_size=256):
    texts=[p.partition("Context:\n")[2].rpartition("\n\nQuestion:")[0] for p in batch.column(0).to_pylist()]
    vectors=enc.encode(texts,normalize=True,max_length=None)
    if index is None:index=faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors,dtype="float32"))
if index.ntotal!=n:raise ValueError(n)
faiss.write_index(index,str(A/"reserve.faiss"))
panel=D/"colibri-six-panel/common-panel.jsonl"
packed=A/"audit-inputs/six-panel.jsonl.gz"
with panel.open("rb") as src,gzip.open(packed,"wb") as dst:shutil.copyfileobj(src,dst)
paths=sorted((A/"audit-inputs").glob("public-*.gz"))+[packed]
sc=subprocess.Popen([sys.executable,str(D/"colibri_semantic_screen.py"),"screen",*map(str,paths),"--pool",str(P),"--index",str(A/"reserve.faiss"),"--out",str(A/"reserve-semantic.json")])
try:
    for p in paths:
        subprocess.run([sys.executable,str(D/"audit_colibri_eval_fragments.py"),"--inputs",str(p),"--include-joined-state","--pool",str(P),"--expected-rows",str(n),"--out",str(A/("reserve-lexical-"+p.name.split(".")[0]+".json"))],check=True)
finally:
    status=sc.wait()
if status:raise SystemExit(status)
