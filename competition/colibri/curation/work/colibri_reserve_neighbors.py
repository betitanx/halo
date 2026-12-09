"""Check unused legal decisions against existing training states and each other."""
import json
from pathlib import Path
import faiss
import pyarrow.parquet as pq
import numpy as np

D=Path(__file__).resolve().parent
A=D/"colibri-public-rebuild"
faiss.omp_set_num_threads(3)
pool=faiss.read_index(str(D/"colibri-semantic-audit/train.faiss"));pool.nprobe=24
res=faiss.read_index(str(A/"reserve.faiss"))
ids=pq.read_table(A/"reserve.parquet",columns=["id"])["id"].to_pylist()
clash=set()
neighbors={}
for start in range(0,len(ids),256):
    data=res.reconstruct_n(start,min(256,len(ids)-start))
    scores,indices=pool.search(data,1)
    clash.update(ids[start+i] for i,score in enumerate(scores[:,0]) if score>=.965)
    # Range search retains every pair beyond the designated near-duplicate threshold.
    lims,score,idx=res.range_search(data,.965)
    for j in range(len(data)):
        near=idx[lims[j]:lims[j+1]]
        if len(near)>1:neighbors[ids[start+j]]=[ids[i] for i in near if i!=start+j]
(A/"reserve-neighbors.json").write_text(json.dumps(dict(old=sorted(clash),near=neighbors))+"\n")
print(len(ids),len(clash),len(neighbors))
