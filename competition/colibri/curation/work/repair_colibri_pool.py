"""Retire evaluation-related source groups and match clean replacement lengths at fixed epoch size."""
from bisect import bisect_left
from collections import Counter, defaultdict
from hashlib import sha256
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from materialize_colibri_222m import digest

D=Path(__file__).resolve().parent
A=D/"colibri-public-rebuild"
O=D.parent/"outputs"
extra="--visible-fields" in sys.argv
parent=O/"colibri-pool-222m.parquet"
manifest=json.loads(parent.with_suffix(".json").read_text())
if digest(parent)!=manifest["sha256"]: raise ValueError("Parent hash changed")

def screen_ids(prefix,semantic,expected):
    files=list(A.glob(prefix))
    if len(files)!=expected:raise ValueError(files)
    hits={r["training_id"] for f in files for r in json.loads(f.read_text())["matches"]}
    return hits|{r["training_id"] for r in json.loads((A/semantic).read_text())["candidates"]}

acts=set(json.loads((A/"sata-excluded-celex.json").read_text()))
old_hits=screen_ids("lexical-public-*.json","semantic.json",8)
reserve_hits=screen_ids("reserve-lexical-*.json","reserve-semantic.json",9)
# Report shared SQuAD pilot passages in the historical release and keep entire affected groups out of the official epoch.
old_hits.update(m["training_id"] for m in json.loads((A/"squad-overlap.json").read_text())["matches"])
if extra:
    old_hits.update(json.loads((A/"toolret-identity-quarantine.json").read_text()))
    old_hits.update(screen_ids("visible-[0-9].json","visible-semantic-parent.json",8))
    reserve_hits.update(screen_ids("extra-reserve-*.json","visible-semantic-reserve.json",8))
    # Linked rows previously inserted from the unused reserve also stay out of the final file.
    reserve_hits.update(old_hits)
p=pq.ParquetFile(parent)
groups=set()
for b in p.iter_batches(columns=["id","source","group"],batch_size=8192):
    for rid,src,g in zip(*(c.to_pylist() for c in b.columns),strict=True):
        if rid in old_hits:groups.add((src,g))
blocked=[]
for b in p.iter_batches(columns=["id","source","group","reference_tokens","prompt"],batch_size=2048):
    for rid,src,g,n,prompt in zip(*(c.to_pylist() for c in b.columns),strict=True):
        if (src,g) in groups or (src=="multi" and g in acts):
            blocked.append((rid,src,n,"pt" if "\n\nQuestion: Qual categoria EuroVoc" in prompt else "en"))
neighbors=json.loads((A/"reserve-neighbors.json").read_text())
taken=set(neighbors["old"])|reserve_hits
res=pq.read_table(A/"reserve.parquet")
options=defaultdict(list)
positions={}
info={}
for row_id,b in enumerate(res.select(["id","group","reference_tokens","prompt"]).to_batches(max_chunksize=256)):
    for rid,g,n,prompt in zip(*(x.to_pylist() for x in b.columns),strict=True):
        if g in acts or rid in taken:continue
        lang="pt" if "\n\nQuestion: Qual categoria EuroVoc" in prompt else "en"
        options[lang].append((n,rid));info[rid]=(n,lang)
for val in options.values():val.sort()
print("groups",len(groups),"retire",len(blocked),"eligible", {k:len(v) for k,v in options.items()},flush=True)
byid=dict(zip(res["id"].to_pylist(),range(len(res)),strict=True))
chosen={}; left=Counter(r[3] for r in blocked)
# Work from longest to shortest so the longest contexts have first access to the scarce tail.
for rid,src,n,lang in sorted(blocked,key=lambda r:(-r[2],r[0])):
    seq=options[lang]
    while seq:
        i=bisect_left(seq,(n,""))
        if i==len(seq) or i>0 and n-seq[i-1][0]<seq[i][0]-n:i-=1
        _,candidate=seq.pop(i)
        if candidate not in taken:break
    else:raise ValueError(f"Insufficient clean {lang} candidates; {left}")
    chosen[rid]=candidate;left[lang]-=1;taken.add(candidate)
    taken.update(neighbors["near"].get(candidate,[]))
delta=sum(r[2] for r in blocked)-sum(info[c][0] for c in chosen.values())
# Change selected lengths using unique, safe donors of the same language until their token total matches exactly.
for attempt in range(6):
    if delta==0:break
    backups={lang:defaultdict(list) for lang in options}
    for lang,seq in options.items():
        for n,c in seq:
            if c not in taken:backups[lang][n].append(c)
    changed=0
    for rid,current in sorted(chosen.items()):
        n,lang=info[current]
        goal=n+delta
        sizes=sorted(backups[lang])
        i=bisect_left(sizes,goal)
        if delta>0:
            if i==len(sizes) or sizes[i]>goal:i-=1
            if i<0 or sizes[i]<=n:continue
        elif delta<0:
            if i==len(sizes) or sizes[i]>=n:continue
        else:break
        nn=sizes[i]
        candidates=backups[lang][nn]
        while candidates and candidates[-1] in taken:candidates.pop()
        if not candidates:
            del backups[lang][nn]
            continue
        c=candidates.pop()
        if not candidates:del backups[lang][nn]
        chosen[rid]=c;taken.add(c);taken.update(neighbors["near"].get(c,[]))
        delta-=nn-n;changed+=1
    if changed==0:break
if delta:raise ValueError(f"Unmatched token difference {delta}")
order=sha256();unique=set();rows=tokens=padded=0
source_rows=Counter();source_tokens=Counter();licenses=defaultdict(set)
target=O/("colibri-2b-treino.parquet" if extra else "colibri-pool-oficial.parquet")
with TemporaryDirectory(dir=O) as tmp:
    tmp=Path(tmp);data=tmp/target.name
    with pq.ParquetWriter(data,p.schema_arrow.remove_metadata(),compression="zstd",compression_level=5) as w:
        for i in range(p.num_row_groups):
            t=p.read_row_group(i).replace_schema_metadata(None)
            ids=t["id"].to_pylist()
            indices=[j for j,r in enumerate(ids) if r in chosen]
            if indices:
                original=t.filter(pa.array([r not in chosen for r in ids]))
                substituted=res.take(pa.array([byid[chosen[ids[j]]] for j in indices])).replace_schema_metadata(None)
                t=pa.concat_tables([original,substituted])
                t=t.take(pc.sort_indices(t,sort_keys=[("reference_tokens","ascending")]))
            if pc.any(pc.not_equal(pc.list_value_length(t["input_ids"]),pc.subtract(t["reference_tokens"],1))).as_py():raise ValueError("Length mismatch")
            if pc.min(t["gold_option"]).as_py()<0 or pc.any(pc.greater_equal(t["gold_option"],pc.list_value_length(t["candidate_token_ids"]))).as_py():raise ValueError("Invalid target")
            lens=t["reference_tokens"].to_pylist()
            if lens!=sorted(lens) or len(t)%8:raise ValueError(i)
            padded+=2*sum(n-1 for n in lens[1::2])
            for rid,src,n,lic,rev in zip(*(t[k].to_pylist() for k in ["id","source","reference_tokens","license","source_revision"]),strict=True):
                if rid in unique or rid in chosen:raise ValueError(rid)
                order.update((rid+"\n").encode());unique.add(rid)
                source_rows[src]+=1;source_tokens[src]+=n;licenses[src].add((lic,rev))
            rows+=len(t);tokens+=sum(lens);w.write_table(t)
    if (rows,tokens,len(unique),len(source_rows))!=(888200,222225241,888200,11):raise ValueError((rows,tokens))
    result=dict(file=target.name,sha256=digest(data),parent_sha256=manifest["sha256"],ordered_ids_sha256=order.hexdigest(),
                rows=rows,reference_tokens=tokens,input_tokens=tokens-rows,padded_input_positions_microbatch2=padded,
                updates=rows//8,warmup_steps=4441,order="same parent windows; stable length sort after deterministic substitution",
                removed_rows=len(blocked),replaced_tokens=sum(r[2] for r in blocked),
                removed_by_source=dict(Counter(r[1] for r in blocked)),replacement_source="multi",
                replacement_languages=dict(Counter(info[c][1] for c in chosen.values())),
                exclusion_protocol="public lexical and approximate semantic hits grouped by source, SQuAD pilot groups, EU citations and English EUROVOC passage anchors across translations; replacement candidates checked against public suite, six-panel, prior training and historical reserves",
                visible_fields_and_toolret_identities=extra,
                sources={s:dict(rows=source_rows[s],reference_tokens=source_tokens[s],license_revision_pairs=sorted(licenses[s])) for s in sorted(source_rows)})
    if target.exists() and digest(target)!=result["sha256"]:raise FileExistsError(target)
    data.replace(target)
    meta=tmp/"manifest.json";meta.write_text(json.dumps(result,indent=2)+"\n");meta.replace(target.with_suffix(".json"))
(A/("replacement-map-final.json" if extra else "replacement-map.json")).write_text(json.dumps(chosen,sort_keys=True)+"\n")
print(json.dumps({k:v for k,v in result.items() if k!="sources"}))
