"""Separate source families first. Exclude matching state text from the evaluation archives."""
from collections import Counter,defaultdict
import gzip
import hashlib
import json
import re
import unicodedata
from pathlib import Path
import ahocorasick
import pyarrow.parquet as pq
from cases import HERE,OUT,make_all,digest
from holdout import heldout

DEST=OUT/'colibri-c4'
W=HERE.parent
SUITE=W/'colibri-public-rebuild/suite-0.3'
C1=OUT/'colibri-continuacao-public-03/decisoes-passagem-unica.jsonl.gz'
C2=OUT/'colibri-c2-pool/decisoes.jsonl.gz'
C3=OUT/'colibri-c3/decisoes.jsonl.gz'
QUOTA={('mintaka','pt-BR'):2222,('clinc150_oos','pt-BR'):850,('winogrande_xl','en'):768,('bank','en'):512,
       ('when','en'):512,('mtop','en'):512,('quartz','en'):256,('ruletaker','en'):512}
def readlines(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:
        for l in f:
            if l.strip():yield json.loads(l)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,records):
    with gzip.GzipFile(filename=str(path),mode='wb',mtime=0) as f:
        for r in records:f.write((json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n').encode())
def write(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
def norm(s):
    return ' '.join(re.findall(r'[^\W_]+',unicodedata.normalize('NFKC',s).casefold()))
def grams(s):
    w=s.split()
    if len(w)<13:return [s]
    return {' '.join(w[i:i+13]) for i in range(len(w)-12)}
def texts(obj):
    if isinstance(obj,str):yield obj
    elif isinstance(obj,dict):
        for v in obj.values():yield from texts(v)
    elif isinstance(obj,list):
        for v in obj:yield from texts(v)
def source_rows(p):
    if p.suffix=='.parquet':
        for b in pq.ParquetFile(p).iter_batches(batch_size=2048,columns=['prompt']):
            yield from b.column(0).to_pylist()
    else:
        for r in readlines(p):
            yield '\n'.join(texts([r.get('state',''),r.get('questions',r.get('question',{}))]))
def screen(entries,files):
    auto=ahocorasick.Automaton();lookup={};labels=defaultdict(set)
    for r in entries:
        state=norm(r['state'])
        for g in grams(state):
            if g not in lookup:
                lookup[g]=len(lookup);auto.add_word(' '+g+' ',lookup[g])
            labels[lookup[g]].add(r['id'])
    auto.make_automaton();seen={};totals={}
    for key,p in files.items():
        hits=set();n=0
        for n,s in enumerate(source_rows(p),1):
            for _,j in auto.iter(' '+norm(s)+' '):hits.add(j)
        banned=set().union(*(labels[h] for h in hits)) if hits else set()
        seen[key]=banned; totals[key]=dict(rows=n,ids=len(banned),sha256=sha(p))
        print(key,n,len(banned),flush=True)
    return set().union(*seen.values()),totals
def query_key(row):
    q=row['questions']['q'];return norm(row['state']),norm(q['instructions']),tuple(sorted(norm(v) for v in q['criteria'].values()))
def source_candidates():
    gathered=defaultdict(list)
    for f in (C1,C2):
        for r in readlines(f):
            k=(r['source'],r['language']);state=norm(r['state'])
            if k not in QUOTA or len(state)<14 or len(state.split())<4:continue
            if len(r['questions']['q']['criteria'])<2:continue
            gathered[k].append(r)
    selected=[]
    for k,v in gathered.items():
        selected.extend(sorted(v,key=lambda r:digest('c4-retention/'+r['id']))[:(len(v) if k[0]=='when' else max(1500,2*QUOTA[k]))])
    return selected
def main():
    DEST.mkdir(exist_ok=True)
    fresh=make_all();test=list(heldout());ret=source_candidates()
    print('proposed',len(fresh),len(test),len(ret),flush=True)
    assert len({query_key(r) for r in fresh})==len(fresh)
    assert len({query_key(r) for r in test})==len(test)
    assert not {query_key(r) for r in test}&{query_key(r) for r in fresh}
    assert not {r['group'] for r in fresh}&{r['group'] for r in test}
    archives={n:SUITE/(n+'.jsonl.gz') for n in ('selected-rows','added-rows','gsm8k-rows')}
    archives.update(retention=W/'colibri-c2-local/inputs.jsonl',rules=W/'colibri-c3-regras/eval-blind.jsonl.gz')
    oldflags,olds=screen(fresh+test,{'original':OUT/'colibri-pool-222m.parquet','C1':C1,'C2':C2,'C3':C3})
    flags,arch=screen(fresh+test+ret,archives)
    freshids={r['id'] for r in fresh};testids={r['id'] for r in test}
    problems=(flags|oldflags)&(freshids|testids)
    if problems:
        write(HERE/'coincidencias.json',[dict(id=r['id'],source=r['source'],group=r['group'],state=r['state']) for r in fresh+test if r['id'] in problems])
        raise ValueError(f'{len(problems)} overlapping new requests; see coincidencias.json')
    # Reserve real sources by project, and guard all held-out 13-word spans and complete shorter messages.
    testparts={g for r in test for g in grams(norm(r['state']))}
    picked=[];counts=Counter();groups=set();states=set()
    for r in ret:
        k=(r['source'],r['language']);group=(r['source'],r['group']);s=norm(r['state'])
        if counts[k]>=QUOTA[k] or r['id'] in flags or group in groups or s in states or testparts.intersection(grams(s)):continue
        picked.append(dict(r,retention_from=r['source'],stratum='retention'));counts[k]+=1;groups.add(group);states.add(s)
    assert counts==Counter(QUOTA),counts
    assert not any(testparts.intersection(grams(norm(r['state']))) for r in fresh)
    full=fresh+picked
    assert len(full)==len({r['id'] for r in full})==len({query_key(r) for r in full})==36864
    assert Counter(r['language'] for r in full)=={'en':18432,'pt-BR':18432}
    save(HERE/'selecionadas.jsonl.gz',sorted(full,key=lambda r:digest('c4-epoch/'+r['id'])))
    save(DEST/'reserva.jsonl.gz',test)
    write(DEST/'auditoria-fontes.json',dict(train=len(full),new=len(fresh),retained=len(picked),test=len(test),old=olds,evaluations=arch,
          flagged_final_new_train=len(problems&freshids),flagged_test=len(problems&testids),excluded_retention_candidates=len(flags&{r['id'] for r in ret}),
          cross_split_state_13grams=0,retention_by_source={k[0]+'/'+k[1]:n for k,n in counts.items()},
          rule='Normalized 13 consecutive state words or complete shorter state; excludes overlap with named archives. Intentional retention is exempt from screening against past training.'))
if __name__=='__main__':main()
