"""Evaluate each distinct decision field once and retain raw restricted logits."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model import BASE, REVISION, load_decider
from eval_prompt import markers
from checkpoint_receipt import checkpoint_receipt


def atomic(path,value):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(value,allow_nan=False)+"\n")
    temp.replace(path)


def get_model(checkpoint):
    if checkpoint:
        _, recipe = checkpoint_receipt(checkpoint)
        tok,model=load_decider(recipe=="residual",checkpoint)
        model=model.to(dtype=torch.bfloat16)
    else:
        tok=AutoTokenizer.from_pretrained(BASE,revision=REVISION)
        model=AutoModelForCausalLM.from_pretrained(BASE,revision=REVISION,dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa")
    return tok,model.eval()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--verify-request", action="store_true")
    p.add_argument("--profile",action="store_true")
    p.add_argument("--seed",type=int,default=3407)
    p.add_argument("--token-budget",type=int,default=16384)
    p.add_argument("--max-batch",type=int,default=64)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    from transformers import set_seed
    set_seed(args.seed)
    apple = None
    if torch.cuda.is_available():
        torch.backends.cuda.enable_cudnn_sdp(False)
        tok, model = get_model(args.checkpoint)
    elif torch.backends.mps.is_available():
        from apple_inference import AppleScorer
        apple = AppleScorer(args.checkpoint, args.seed)
        tok = apple.tokenizer
        args.max_batch = min(8, args.max_batch)
        args.token_budget = min(3072, args.token_budget)
    else:
        raise RuntimeError("Evaluation requires CUDA or Apple silicon with MLX")
    t=pq.read_table(args.inputs)
    cfg=json.loads(args.inputs.with_suffix(".json").read_text())
    codes=[token for _,token in markers(lambda s:tok.encode(s,add_special_tokens=False))]
    if codes!=cfg["marker_ids"] or len(t)!=cfg["distinct"]:raise ValueError("Tokenization mismatch")
    t=t.take(pc.sort_indices(t,sort_keys=[("n","ascending"),("uid","ascending")]))
    if args.profile:
        t=t.take(pa.array(sorted(set([*range(0,len(t),96),len(t)-1]))))
    identity={"checkpoint":str(args.checkpoint) if args.checkpoint else BASE+"@"+REVISION,
              "adapter_sha256":checkpoint_receipt(args.checkpoint)[0] if args.checkpoint else None,
              "dataset":args.inputs.name, "fields":len(t), "profile":args.profile,
              "sorted_uid_sha256":sha256(b"".join(t["uid"].to_pylist())).hexdigest(),
              "token_budget":args.token_budget, "max_batch":args.max_batch, "seed":args.seed}
    if apple:
        identity["runtime"] = "mlx"
        identity["parity_policy"] = "first-field-per-batch-v1; singleton on probability drift above 0.05 or changed argmax"
    seal=args.out/"identity.json"
    if seal.exists():
        if json.loads(seal.read_text())!=identity:raise ValueError("Predictions belong to different weights or inputs")
    elif any(args.out.glob("block-*.parquet")):
        raise ValueError("Cannot resume unsealed output blocks")
    else:
        atomic(seal,identity)
    if args.verify_request:
        if apple:
            raise ValueError("Use decide.py for a standalone request on Mac")
        from decide import decide_loaded
        options = {f"slot_{n}": f"Storage compartment {n}" for n in range(31)}
        request = {"state": {"compartment": 28, "open": True}, "questions": {
            "slot": {"type": "choice", "instructions": "Which compartment is specified?", "criteria": options},
            "open": {"type": "noul", "instructions": "Is the compartment open?"}}}
        response = decide_loaded(request, tok, model, "Colibri-2B")
        answer = response["answers"]["slot"]
        dist = answer["probabilities"]
        if (set(dist) != set(options) or not np.isclose(sum(dist.values()),1) or
                answer["choice"] != max(dist, key=dist.get) or answer["confidence"] != dist[answer["choice"]] or
                not 0 <= response["answers"]["open"]["noul"] <= 1):
            raise ValueError("Single-request output contract failed")
        atomic(args.out/"request-interface.json", {"adapter_sha256": identity["adapter_sha256"],
               "checkpoint": identity["checkpoint"], "gpu": torch.cuda.get_device_name(0),
               "request": request, "response": response, "temperature": 1.0})
    lengths=np.asarray(t["n"])
    marker_tensor=None if apple else torch.tensor(codes,device="cuda")
    checked=0; max_delta=0.;near_ties=0; batch_durations=[];nscored=0;processed=0
    fallback_batches = []
    start=time.perf_counter()
    schema=pa.schema({"uid":pa.binary(32),"logits":pa.list_(pa.float32()),"batch_start":pa.int32(),"batch_ms":pa.float64()})
    pending=[]
    def infer(seqs,maximum):
        if apple:
            return apple.score(seqs, codes[:maximum])
        width=max(map(len,seqs))
        ids=np.full((len(seqs),width),tok.pad_token_id,dtype=np.int64)
        mask=np.zeros_like(ids)
        for i,seq in enumerate(seqs):
            ids[i,-len(seq):]=seq;mask[i,-len(seq):]=1
        return model(input_ids=torch.as_tensor(ids,device="cuda"),attention_mask=torch.as_tensor(mask,device="cuda"),
                     use_cache=False,logits_to_keep=1).logits[:,-1].index_select(-1,marker_tensor[:maximum]).float().cpu().numpy()

    block_size = 128 if apple else 2048
    for block_start in range(0,len(t),block_size):
        dest=args.out/f"block-{block_start:06}.parquet"
        nblock=min(block_size,len(t)-block_start)
        if dest.exists():
            if not pq.read_table(dest,columns=["uid"])["uid"].equals(t.slice(block_start,nblock)["uid"]):raise ValueError("Incomplete prediction block")
            continue
        i=block_start
        while i<block_start+nblock:
            end=i+1
            while end<block_start+nblock and end-i<args.max_batch and int(lengths[end])*(end-i+1)<=args.token_budget:end+=1
            b=t.slice(i,end-i);sequences=b["input_ids"].to_pylist();counts=b["choices"].to_pylist();uids=b["uid"].to_pylist()
            tick=time.perf_counter()
            with torch.inference_mode():
                raw=infer(sequences,max(counts))
                if not np.isfinite(raw).all():raise FloatingPointError("Nonfinite output")
                # Exercise short and long fields, including a maximally padded row, against batch one.
                if (apple and len(sequences) > 1) or (not apple and checked<10 and (i==0 or i//512!=end//512)):
                    singleton=infer(sequences[:1],counts[0])[0]
                    actual=raw[0,:counts[0]]
                    d=np.abs(torch.softmax(torch.tensor(singleton),0).numpy()-torch.softmax(torch.tensor(actual),0).numpy()).max()
                    max_delta=max(max_delta,float(d));checked+=1
                    if actual.argmax()!=singleton.argmax():near_ties+=1
                    if apple and (d > .05 or actual.argmax() != singleton.argmax()):
                        # Make individual forwards authoritative for every member of this batch.
                        raw = [singleton, *(infer([seq], count)[0] for seq, count in zip(sequences[1:], counts[1:], strict=True))]
                        if not all(np.isfinite(row).all() for row in raw):
                            raise FloatingPointError("Nonfinite singleton logits")
                        fallback_batches.append({"start": i, "rows": len(sequences), "max_probability_delta": float(d)})
                    elif d > .05:
                        raise ValueError(f"Batch parity failed: {d}")
                batch_durations.append(time.perf_counter()-tick)
            pending.extend(dict(uid=uid,logits=row[:count].tolist(),batch_start=i,batch_ms=batch_durations[-1]*1000) for uid,row,count in zip(uids,raw,counts,strict=True))
            nscored+=len(sequences);processed+=int(lengths[i:end].sum());i=end
        tmp=dest.with_suffix(".tmp")
        pq.write_table(pa.Table.from_pylist(pending,schema=schema),tmp,compression="zstd");tmp.replace(dest);pending.clear()
        seconds=time.perf_counter()-start
        print("COLIBRI_EVAL",block_start+nblock,len(t),processed,round(processed/seconds,1),flush=True)
    if sum(pq.ParquetFile(f).metadata.num_rows for f in args.out.glob("block-*.parquet"))!=len(t):raise ValueError("Coverage mismatch")
    elapsed=time.perf_counter()-start
    proof=dict(fields=len(t),tokens=int(lengths.sum()),this_attempt_fields=nscored,this_attempt_tokens=processed,
               this_attempt_seconds=elapsed,useful_tokens_s=processed/elapsed,parity_checked=checked,
               maximum_probability_delta=max_delta,changed_argmax=near_ties,max_length=int(lengths[-1]),profile=args.profile,
               checkpoint=str(args.checkpoint) if args.checkpoint else BASE+"@"+REVISION)
    if apple:
        proof["singleton_fallback_batches"] = fallback_batches
        proof["singleton_fallback_fields"] = sum(batch["rows"] for batch in fallback_batches)
    atomic(args.out/"complete.json",proof)
    print("COLIBRI_EVAL_DONE",json.dumps(proof),flush=True)


if __name__=="__main__":main()
