"""Freeze candidate decisions for a single supervised pass from each C3 checkpoint."""
import csv
import gzip
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict, deque
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'outputs'
DEST = OUT / 'colibri-c4-fechamento'
REF = OUT / 'colibri-c4-alternativas-10k'
RAW = HERE / 'fontes'
sys.path.insert(0, str(HERE.parent / 'colibri-c4-pool'))
from select_pool import C1, C2, C3, SUITE, readlines, save, screen, norm, sha
from pack_epoch import render, meter


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def reserved(key):
    return int(digest(key)[:8], 16) % 5 == 0


def table(name):
    with (RAW / f'wands-{name}.tsv').open() as f:
        yield from csv.DictReader(f, delimiter='\t')


def row(ident, group, state, instruction, options, gold, provenance):
    return dict(id=ident, group=group, language='en', state=state,
                questions={'q': dict(type='choice', instructions=instruction, criteria=options)},
                expected={'q': gold}, provenance=provenance)


def wands():
    queries = {r['query_id']: r['query'].strip() for r in table('query')}
    products = {r['product_id']: r for r in table('product')}
    levels = {'Exact': 2, 'Partial': 1, 'Irrelevant': 0}
    groups = defaultdict(lambda: defaultdict(list))
    ratings=defaultdict(set)
    for label in table('label'):
        ratings[label['query_id'],label['product_id']].add(label['label'])
    for (qid,pid),votes in ratings.items():
        if len(votes)!=1:
            continue
        rating=next(iter(votes))
        prod = products[pid]
        title = norm(prod['product_name'])
        if len(title.split()) < 3 or reserved('query/'+norm(queries[qid])) != reserved('title/'+title):
            continue
        groups[qid][levels[rating]].append(pid)
    seen_titles = set()
    result = []
    # Give every query a chance before spending more examples on large groups.
    queues = {qid: {level: deque(sorted(values, key=lambda p:digest(qid+'/'+p)))
                    for level, values in g.items()} for qid,g in groups.items()}
    for k in range(42):
        for qid in sorted(groups, key=lambda q: digest(q)):
            qa = queues[qid]
            a,b = [(2,0),(2,1),(1,0)][k%3]
            pair = []
            for level in (a,b):
                while qa.get(level):
                    pid = qa[level].popleft()
                    title = norm(products[pid]['product_name'])
                    if title not in seen_titles and title not in [t for _,t in pair]:
                        pair.append((pid,title))
                        break
            if len(pair) < 2:
                continue
            seen_titles.update(t for _,t in pair)
            p1,p2 = [p for p,_ in pair]
            rid = 'wands-'+qid+'-'+p1+'-'+p2
            gold = 'a' if int(digest(rid)[0],16)%2==0 else 'b'
            items = (p1,p2) if gold=='a' else (p2,p1)
            options = {}
            for letter,pid in zip('ab',items):
                prod = products[pid]
                short = ' '.join(prod['product_description'].split()[:36])
                options[letter] = f"{prod['product_name']} ({prod['product_class']}). {short}"
            query = queries[qid]
            rec = row(rid, norm(query), query, 'Which listing is a better match for the shopper’s search?', options,gold,
                      dict(query=qid,products=items,grades=[(a if key==gold else b) for key in 'ab']))
            # Screen independent lexical excerpts of each product as well as the pair.
            snippets = [' '.join(products[p]['product_description'].split()[:36]) for p in items]
            result.append((rec,reserved('query/'+norm(query)),[s for s in snippets if len(s.split())>=6]))
    return result


def tools_positive():
    raw = json.loads((RAW/'toolace.json').read_bytes())
    allowed = re.compile(r'\b(weather|music|movies?|books?|recipes?|sports?|soccer|football|hotels?|flights?|restaurants?|museum|artwork|concerts?|podcasts?|tourism|airport|games?|basketball|tennis|trains?|ingredients?)\b',re.I)
    avoid = re.compile(r'https?://|@|password|account number|\b(?:wallet|token|hack|exploit|vulnerability|malware|weapon|gun|rifle|bomb|pathogen|pesticide|phishing|suicide|credit card|drug|diagnos|encryption|keylogger|cryptocurrency)\w*\b|[\u3400-\u9fff]',re.I)
    seen=set()
    per_family=Counter()
    result=[]
    for record in sorted(raw,key=lambda v:digest(v['conversations'][0]['value'])):
        turns=record['conversations']
        if len(turns)<2 or [t['from'] for t in turns[:2]]!=['user','assistant']:
            continue
        request,answer = [t['value'].strip() for t in turns[:2]]
        match=re.fullmatch(r'\[([^\[\]()]+)\(([^\[\]()]*)\)\]',answer)
        if not match or not 6 <= len(request.split()) <= 110 or not request.isascii() or not allowed.search(request):
            continue
        try:
            s=record['system']; menu,_=json.JSONDecoder().raw_decode(s[s.index('[{'):])
        except (ValueError,KeyError):
            continue
        names=[m['name'] for m in menu]
        if not 2<=len(menu)<=8 or len(set(names))!=len(names) or match[1] not in names:
            continue
        desc=[m['description'].strip() for m in menu]
        if min(map(len,desc))<8 or max(map(len,desc))>380 or len(set(map(norm,desc)))!=len(desc):
            continue
        if avoid.search(' '.join([request]+names+desc)) or not allowed.search(request+' '+desc[names.index(match[1])]):
            continue
        family=norm(match[1]); key=norm(request)
        if key in seen or per_family[family]>=8:
            continue
        seen.add(key); per_family[family]+=1
        opts={str(i):d for i,d in enumerate(desc)}
        r=row('toolace-'+digest(request)[:24],family,request,'Which available function addresses the user’s request?',opts,
              str(names.index(match[1])),dict(names=names,observed_first_call=match[1]))
        result.append((r,reserved('function/'+family),[request]))
    return result


def candidate_archive():
    candidates=wands()+tools_positive()
    files={'inicial':OUT/'colibri-pool-222m.parquet','C1':C1,'C2':C2,'C3':C3,
           'reserva6':HERE.parent/'colibri-c2-local/inputs.jsonl','regras':HERE.parent/'colibri-c3-regras/eval-blind.jsonl.gz'}
    files.update({p.name:p for p in sorted(SUITE.glob('*.jsonl.gz'))})
    snippets=[dict(id=r['id'],state=s) for r,_,parts in candidates for s in parts]
    banned,summary=screen(snippets,files)
    accepted=[(r,hold) for r,hold,parts in candidates if parts and r['id'] not in banned]
    save(HERE/'triados-consenso.jsonl.gz',({'r':r,'hold':ho} for r,ho in accepted))
    counts=Counter((r['id'].split('-')[0],ho) for r,ho in accepted)
    (DEST/'triagem.json').write_text(json.dumps(dict(considerados=len(candidates),arquivos=summary,
        excluidos_por_sobreposicao=len(banned),elegiveis={f'{s}/{h}':n for (s,h),n in counts.items()},
        fontes_sha256={f.name:sha(f) for f in RAW.glob('*') if f.name.startswith(('wands-','toolace.'))}),indent=2))
    print('candidate counts',counts,flush=True)


def ordered(rows):
    return sorted(rows,key=lambda r:digest('c4-final/'+r['id']))


def select():
    dataset=list(readlines(HERE/'triados-consenso.jsonl.gz'))
    new=defaultdict(list)
    for item in dataset:
        r=item['r']
        new[r['id'].split('-')[0],item['hold']].append(r)
    for key in new:
        new[key]=ordered(new[key])
    hold = new['wands',True][:512]+new['toolace',True][:192]
    save(DEST/'reserva-fontes-novas.jsonl.gz',hold)
    retail=list(readlines(REF/'retail-train.jsonl.gz'))
    capacity=[r for r in readlines(REF/'raciocinio-e-acoes-train.jsonl.gz') if r['id'].startswith('capacidade-')]
    aqua=list(readlines(REF/'aqua-en-train.jsonl.gz'))
    stores={
        'retail-en':[r for r in retail if r['language']=='en'],
        'retail-pt-BR':[r for r in retail if r['language']=='pt-BR'],
        'capacidade-pt-BR':capacity,'aqua-en':aqua,'wands-en':new['wands',False],'toolace-en':new['toolace',False]}
    configurations={
        'R03':{'aqua-en':8192,'capacidade-pt-BR':2560,'retail-en':2560,'retail-pt-BR':5120,'wands-en':2048},
        'R07':{'retail-en':5120,'retail-pt-BR':5120,'capacidade-pt-BR':2560,'wands-en':4096,'toolace-en':min(1024,len(new['toolace',False])//64*64)}}
    # Preserve signs, units and decimal separators in algebra and monetary amounts.
    def visible(text):
        return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())
    def meaning(r):
        q=r['questions']['q']
        return (visible(r['state']),visible(q['instructions']),tuple(sorted(visible(v) for v in q['criteria'].values())))
    removed={}
    for key,data in stores.items():
        targets=defaultdict(set)
        for r in data:
            q=r['questions']['q']
            targets[meaning(r)].add(visible(q['criteria'][r['expected']['q']]))
        unique={}
        for r in data:
            k=meaning(r)
            if len(targets[k])==1:
                unique.setdefault(k,r)
        removed[key]=len(data)-len(unique)
        stores[key]=list(unique.values())
    audit={}
    for j,(model,quotas) in enumerate(configurations.items()):
        quotas={k:min(n,len(stores[k])//64*64) for k,n in quotas.items()}
        parts={k:stores[k][:n] for k,n in quotas.items()}
        assert all(len(parts[k])==n for k,n in quotas.items())
        rs=ordered([r for data in parts.values() for r in data])
        assert len(rs)==len({r['id'] for r in rs})
        semantic_keys=[meaning(r) for r in rs]
        assert len(rs)==len(set(semantic_keys))
        assert not {r['id'] for r in rs}&{r['id'] for r in hold}
        for source in ('wands','toolace'):
            assert not {r['group'] for r in rs if r['id'].startswith(source+'-')}&{r['group'] for r in hold if r['id'].startswith(source+'-')}
        # Length bucket inside a short shuffled window, reused for metering and payload.
        seq=[]
        for offset in range(0,len(rs),512):
            window=[]
            for r in rs[offset:offset+512]:
                encoded=render(r,offset+len(window))[j]
                assert 0<=encoded['gold_option']<len(r['questions']['q']['criteria'])
                size=len(encoded['input_ids']);assert size<=4096
                window.append((size,r))
            seq.extend(sorted(window,key=lambda e:e[0]))
        lens=[s for s,_ in seq]; dest=DEST/(model+'-C4.jsonl.gz')
        save(dest,(r for _,r in seq))
        batch=(2,64)[j]
        old=pc.list_value_length(pq.read_table(OUT/'colibri-c3'/(model+'.parquet'),columns=['input_ids']).column(0)).to_pylist()
        billed=meter(lens,batch); ref=meter(old,batch)
        rel=max(len(lens)/len(old),sum(lens)/sum(old),*(v/ref[k] for k,v in billed.items()))
        active=(17.1,18.69)[j]*rel; times=[active+4,active/.85+5]; rate=(3.613392,7.226784)[j]
        audit[model]=dict(decisoes=len(rs),fontes=quotas,idiomas=dict(Counter(r['language'] for r in rs)),tokens=sum(lens),
                          max_tokens=max(lens),lotes=billed,minutos=times,usd=[v*rate/60 for v in times],sha256=sha(dest))
        print(model,audit[model],flush=True)
    assert sum(v['usd'][1] for v in audit.values())<=6.5
    (DEST/'medicao.json').write_text(json.dumps(dict(modelos=audit,duplicatas_ou_conflitos_por_estoque=removed,reservas={k:sum(r['id'].startswith(k) for r in hold) for k in ('wands','toolace')},reserva_sha256=sha(DEST/'reserva-fontes-novas.jsonl.gz')),indent=2)+'\n')


if __name__=='__main__':
    if not (HERE/'triados-consenso.jsonl.gz').exists():
        candidate_archive()
    select()
