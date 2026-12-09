"""Screen source text carried in questions and options as well as in request states."""
from collections import Counter
from hashlib import sha256
import gzip,json,re
from pathlib import Path
from decision_index.suite.io import Suite
D=Path(__file__).resolve().parent
A=D/'colibri-public-rebuild'
dest=A/'visible-fields';dest.mkdir(exist_ok=True)
files=[gzip.open(dest/f'visible-{i}.jsonl.gz','wt',compresslevel=1) for i in range(8)]
sem=gzip.open(dest/'semantic-visible.jsonl.gz','wt',compresslevel=1)
seen=set(); semantic_seen=set();counts=Counter()
def leaf(x):
    if isinstance(x,str):yield x
    elif isinstance(x,dict):
        for v in x.values():yield from leaf(v)
    elif isinstance(x,list):
        for v in x:yield from leaf(v)
def screen(row):
    e=row['_evaluation'];cid=str(e['catalog_id']);rid=e['run_id']
    for qid,question in row['questions'].items():
        q=question['instructions'];criteria=question.get('criteria',{})
        candidates=[('instruction',v) for v in leaf(q)]+[('option',v) for v in leaf(criteria)]
        for kind,value in candidates:
            words=re.findall(r'\w+',value.casefold())
            if len(words)<8:continue
            digest=sha256(' '.join(words).encode()).hexdigest()
            if (cid,digest) in seen:continue
            seen.add((cid,digest));counts[kind]+=1
            record={'state':value,'_evaluation':{'catalog_id':cid,'run_id':rid+'/'+qid+'/'+kind+'/'+digest[:10]}}
            line=json.dumps(record,ensure_ascii=False)+'\n';files[int(digest[0],16)%8].write(line)
            # Similarity of isolated options is not evidence of a shared case. Search semantic instruction text.
            if kind=='instruction' and digest not in semantic_seen:
                semantic_seen.add(digest);sem.write(line)
try:
    for r in Suite(A/'suite-0.3',edition='0.3').rows(apply_exclusions=True):screen(r)
    for line in (D/'colibri-six-panel/common-panel.jsonl').open():screen(json.loads(line))
finally:
    for f in [*files,sem]:f.close()
print(dict(counts),len(semantic_seen))
