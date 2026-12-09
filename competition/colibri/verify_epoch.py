"""Independently reproduce the token counts and choice vocabulary from every training prompt."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import string
import time

import pyarrow.parquet as pq
from tokenizers import Tokenizer

TOKENIZER_SHA="5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
POOL_SHA="5ac7349240a4090cd6cafb3ae5a6ab54923539ced0bae02100130853174814e8"
ORDER_SHA="24fae717e92720cfad66ee085d99faac9e38936273cfb63f7fa56c6457b75bf1"


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def main():
    p=argparse.ArgumentParser()
    for name in ("pool","tokenizer","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    if (checksum(a.pool),checksum(a.tokenizer))!=(POOL_SHA,TOKENIZER_SHA):raise ValueError("Input revisions changed")
    tok=Tokenizer.from_file(str(a.tokenizer))
    encoded=[tok.encode(" "+s,add_special_tokens=False).ids for s in string.ascii_uppercase]
    codes=[values[0] for values in encoded]
    if any(len(v)!=1 for v in encoded) or len(set(codes))!=26:raise ValueError("Unexpected choice markers")
    count=total=0;seen=set();order=sha256();per_source=Counter();started=time.monotonic()
    for batch in pq.ParquetFile(a.pool).iter_batches(batch_size=1024,columns=[
             "id","source","prompt","input_ids","candidate_token_ids","gold_option","reference_tokens"]):
        fields=batch.to_pydict()
        tokens=tok.encode_batch(fields["prompt"])
        for rid,source,x,stored,options,gold,n in zip(fields["id"],fields["source"],tokens,fields["input_ids"],
                fields["candidate_token_ids"],fields["gold_option"],fields["reference_tokens"],strict=True):
            if x.ids!=stored or len(x.ids)+1!=n or not 2<=len(options)<=26 or options!=codes[:len(options)] or not 0<=gold<len(options):
                raise ValueError("Prompt, options or supervised token mismatch at "+rid)
            if rid in seen:raise ValueError("Duplicate decision ID")
            seen.add(rid);order.update((rid+"\n").encode());count+=1;total+=n;per_source[source]+=n
    if (count,total,order.hexdigest())!=(888200,222225241,ORDER_SHA):raise ValueError("Global epoch mismatch")
    report={"rows":count,"reference_tokens":total,"input_tokens":total-count,"per_source_reference_tokens":per_source,
            "pool_sha256":POOL_SHA,"tokenizer_sha256":TOKENIZER_SHA,"ordered_ids_sha256":ORDER_SHA,
            "all_prompts_retokenized":True,"all_valid_choice_lists_verified":True,"wall_seconds_cpu":time.monotonic()-started}
    a.out.write_text(json.dumps(report,indent=2)+"\n")
    print("VERIFIED_EPOCH",count,total)

if __name__=="__main__":main()
