"""Approximate semantic retrieval for the frozen training and evaluation manifests."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

import faiss
from model2vec import StaticModel
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT/"work/colibri-semantic-audit"
DIR.mkdir(exist_ok=True)
POOL = ROOT/"outputs/colibri-pool-222m.parquet"
ENCODER = ROOT/"work/colibri-semantic-encoder"
N = 888_200


def compact(value):
    if isinstance(value,str): return value
    if isinstance(value,list): return " ".join(compact(v) for v in value)
    if isinstance(value,dict): return " ".join(f"{k} {compact(v)}" for k,v in value.items())
    return str(value)


def index_train():
    enc=StaticModel.from_pretrained(ENCODER)
    offsets=0
    vectors=None
    for batch in pq.ParquetFile(POOL).iter_batches(batch_size=2048,columns=["prompt"]):
        contexts=[]
        for p in batch.column(0).to_pylist():
            _,start,rest=p.partition("Context:\n")
            ctx,end,_=rest.rpartition("\n\nQuestion:")
            if not start or not end: raise ValueError(offsets)
            contexts.append(ctx)
        arr=enc.encode(contexts,normalize=True,max_length=None)
        if not np.isfinite(arr).all(): raise ValueError("Nonfinite embedding")
        if vectors is None:
            vectors=np.lib.format.open_memmap(DIR/"training.npy",mode="w+",dtype=np.float16,shape=(N,arr.shape[1]))
        vectors[offsets:offsets+len(arr)]=arr
        offsets+=len(arr)
        if offsets % 131072 < len(arr): print("encoded",offsets,flush=True)
    if offsets!=N: raise ValueError(offsets)
    vectors.flush()
    d=vectors.shape[1]
    index=faiss.index_factory(d,"IVF2048,Flat",faiss.METRIC_INNER_PRODUCT)
    index.cp.niter=12
    index.cp.seed=3407
    index.train(np.ascontiguousarray(vectors[::8],dtype=np.float32))
    for i in range(0,N,8192):
        index.add(np.ascontiguousarray(vectors[i:i+8192],dtype=np.float32))
    if index.ntotal!=N: raise ValueError(index.ntotal)
    faiss.write_index(index,str(DIR/"train.tmp"))
    (DIR/"train.tmp").replace(DIR/"train.faiss")
    print("indexed",N,d,flush=True)


def screen(paths,output,pool=POOL,index_path=DIR/"train.faiss"):
    enc=StaticModel.from_pretrained(ENCODER)
    index=faiss.read_index(str(index_path))
    if hasattr(index,"nprobe"): index.nprobe=16
    mapped=pq.read_table(pool,columns=["id","source"])
    assert index.ntotal==len(mapped)
    identifiers=mapped["id"].to_pylist();sources=mapped["source"].to_pylist()
    seen=set(); seen_requests=set(); candidates=[]; totals=Counter(); bucket=[]; queries=[]; staged=0

    def flush():
        if not queries: return
        vec=enc.encode(queries,normalize=True,max_length=4096)
        scores, positions=index.search(np.ascontiguousarray(vec,dtype=np.float32),5)
        for meta, similarities, offsets in zip(bucket,scores,positions,strict=True):
            for score,i in zip(similarities,offsets,strict=True):
                if i < 0 or score < 0.94: continue
                candidates.append({"catalog":meta[0],"run_id":meta[1],"state_sha256":meta[2],
                                   "training_id":identifiers[i],"source":sources[i],"cosine":round(float(score),5)})
        bucket.clear();queries.clear()

    for p in paths:
        reader=gzip.open if p.suffix==".gz" else open
        with reader(p,"rt") as f:
            for line in f:
                row=json.loads(line); meta=row["_evaluation"];catalog=str(meta["catalog_id"])
                key=(catalog,str(meta["run_id"]))
                if key in seen_requests: continue
                seen_requests.add(key);totals[catalog]+=1
                state=compact(row["state"]).strip()
                if not state: continue
                digest=sha256(state.encode()).hexdigest()
                state_key=(catalog,digest)
                if state_key in seen: continue
                seen.add(state_key);queries.append(state);bucket.append((catalog,key[1],digest));staged+=1
                if len(queries)==256: flush()
        print("screened",p.name,len(seen_requests),staged,len(candidates),flush=True)
    flush()
    report={"train_rows_indexed":index.ntotal,"catalog_requests":dict(totals),"distinct_states_screened":staged,
            "encoder":"minishlab/potion-multilingual-128M@73908c3438cf03b6a01bcb9611d62b23d0726f08",
            "retrieval":f"cosine; {type(index).__name__}, nprobe={getattr(index, 'nprobe', 'all')}, top 5, threshold=0.94; evaluation text up to 4096 encoder tokens",
            "candidate_count":len(candidates),"candidates":candidates}
    tmp=output.with_suffix(".partial");tmp.write_text(json.dumps(report)+"\n");tmp.replace(output)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["index","screen"]);p.add_argument("inputs",type=Path,nargs="*")
    p.add_argument("--pool",type=Path,default=POOL);p.add_argument("--index",type=Path,default=DIR/"train.faiss");p.add_argument("--out",type=Path);a=p.parse_args();faiss.omp_set_num_threads(3)
    if a.mode=="index": index_train()
    else: screen(a.inputs,a.out,a.pool,a.index)
