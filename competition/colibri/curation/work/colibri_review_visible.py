from pathlib import Path
from collections import Counter
import difflib,gzip,json,re
import pyarrow.parquet as pq
D=Path(__file__).resolve().parent;A=D/'colibri-public-rebuild'
pairs={}
for f in sorted(A.glob('visible-[0-9].json')):
    for r in json.loads(f.read_text())['matches']:
        for cid,uid in r['eval_cases']:
            pairs[(r['training_id'],uid)]=[cid,r['source'],r['kind']]
for fname in ['visible-semantic-parent.json','visible-semantic-reserve.json']:
    for r in json.loads((A/fname).read_text())['candidates']:
        pairs.setdefault((r['training_id'],r['run_id']),[r['catalog'],r['source'],'semantic'])
needed={r for r,u in pairs};qs={u for r,u in pairs}
tr={}
for batch in pq.ParquetFile(D.parent/'outputs/colibri-pool-oficial.parquet').iter_batches(columns=['id','prompt'],batch_size=4096):
    for r,p in zip(*(v.to_pylist() for v in batch.columns)):
        if r in needed:tr[r]=p
ev={}
for f in sorted((A/'visible-fields').glob('visible-*.gz')):
    for l in gzip.open(f,'rt'):
        row=json.loads(l);uid=row['_evaluation']['run_id']
        if uid in qs:ev[uid]=row['state']
out=[]
for (r,u),(cid,source,method) in pairs.items():
    if r not in tr:continue
    e=ev[u];p=tr[r];te=re.findall(r'\w+',e.casefold());tp=re.findall(r'\w+',p.casefold())
    m=difflib.SequenceMatcher(None,te,tp,autojunk=False).find_longest_match()
    block=te[m.a:m.a+m.size]
    nm=re.findall(r'"name"\s*:\s*"([^"]+)"',p)
    ename=re.findall(r'"name"\s*:\s*"([^"]+)"',e)
    out.append(dict(id=r,eid=u,catalog=cid,source=source,method=method,longest=block,reference_words=len(te),
                    train_schema_names=nm[:3],eval_schema_names=ename[:3],same_schema=bool(set(nm)&set(ename))))
(A/'visible-review.json').write_text(json.dumps(out)+'\n')
for cid,src in sorted({(x['catalog'],x['source']) for x in out}):
    g=[x for x in out if x['catalog']==cid and x['source']==src]
    top=max(g,key=lambda r:sum(t.isalpha() and len(t)>2 for t in r['longest']))
    print(cid,src,len(g),'same function',sum(x['same_schema'] for x in g),'longest',str(top['longest'][:16]),'size',len(top['longest']))
