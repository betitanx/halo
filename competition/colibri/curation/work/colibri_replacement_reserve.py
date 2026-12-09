"""Prepare unused same-revision MultiEURLEX decisions for one-for-one replacement."""
from collections import Counter
from pathlib import Path
import json
import string
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from colibri_pool250_build import digest, norm, render, SENSITIVE, RAW, META
from colibri_pool250_typed import multi
from colibri_pool250_audit import fingerprints, reserves

D=Path(__file__).resolve().parent
OUT=D/'colibri-public-rebuild'
src=pq.ParquetFile(D.parent/'outputs/colibri-pool-222m.parquet')
protected, stats=reserves()
seen=set()
ids=set()
for batch in src.iter_batches(columns=['source','source_id','prompt'], batch_size=4096):
    for source,uid,prompt in zip(*(a.to_pylist() for a in batch.columns),strict=True):
        state=prompt.partition('Context:\n')[2].rpartition('\n\nQuestion:')[0]
        seen.add(digest(norm(state)))
        if source=='multi': ids.add(uid)
print("prior states",len(seen),"reserved",dict(stats),flush=True)
tok=Tokenizer.from_file(str(RAW/'qwen35-2b-tokenizer.json'))
letters=[tok.encode(' '+x,add_special_tokens=False).ids[0] for x in string.ascii_uppercase]
rev=json.loads((META/'multi.json').read_text())['sha']
rows=[]; n=0
with pq.ParquetWriter(OUT/'reserve.tmp',src.schema_arrow.remove_metadata(),compression='zstd') as w:
    for uid,group,category,state,q,options,gold,license_id,lang in multi(Counter()):
        if uid in ids or not all(options.values()) or any(SENSITIVE.search(x) for x in (state,q,*options.values())): continue
        h=digest(norm(state))
        if h in seen or h in protected or any(fp in protected for fp in fingerprints(state)):continue
        rid=digest('multi:'+uid)
        full=render(rid,state,q,options,gold)
        enc=tok.encode(full).ids
        if len(enc)>4096:continue
        prompt=full.rsplit(' ',1)[0]
        i=string.ascii_uppercase.index(full[-1])
        if enc[-1]!=letters[i] or i>=len(options):raise ValueError(uid)
        rows.append(dict(id=rid,original_id=rid,source='multi',source_id=uid,source_revision=rev,group=group,license=license_id,
                         prompt=prompt,input_ids=enc[:-1],candidate_token_ids=letters[:len(options)],gold_option=i,reference_tokens=len(enc)))
        seen.add(h);ids.add(uid);n+=1
        if len(rows)>=256:
            w.write_table(pa.Table.from_pylist(rows,schema=src.schema_arrow.remove_metadata()));rows=[]
    if rows:w.write_table(pa.Table.from_pylist(rows,schema=src.schema_arrow.remove_metadata()))
(OUT/'reserve.tmp').replace(OUT/'reserve.parquet')
print("unused candidates",n,flush=True)
