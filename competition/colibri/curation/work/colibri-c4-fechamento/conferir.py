from pathlib import Path
import csv,gzip,hashlib,json,re,collections
from collections import Counter
here=Path(__file__).resolve().parent
root=here.parents[1]
dst=root/'outputs'/'colibri-c4-fechamento'
raw=here/'fontes'

def load(path):
    with gzip.open(path,'rt') as f:
        return [json.loads(line) for line in f]

def words(text):
    return set(re.findall('[a-z0-9]+',text.lower()))-set('the and a an this that to of is can me i you it in for with my are at which would could what some on be get please have want list find from as'.split())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def official(name):
    with (raw/f'wands-{name}.tsv').open() as f:
        return list(csv.DictReader(f,delimiter='\t'))

ranks={'Exact':2,'Partial':1,'Irrelevant':0}
labels={(r['query_id'],r['product_id']):ranks[r['label']] for r in official('label')}
queries={r['query_id']:r['query'] for r in official('query')}
tools={}
for r in json.loads((raw/'toolace.json').read_text()):
    question=r['conversations'][0]['value'].strip()
    if len(r['conversations'])>1:
        tools.setdefault(question,[]).append(r)
def check(r):
    q=r['questions']['q']; key=r['expected']['q']
    assert key in q['criteria']
    if r['id'].startswith('wands-'):
        p=r['provenance'];grades=[labels[(p['query'],code)] for code in p['products']]
        assert grades[0]!=grades[1] and r['state']==queries[p['query']].strip()
        assert key==('a' if grades[0]>grades[1] else 'b')
    if r['id'].startswith('toolace-'):
        p=r['provenance'];name=p['names'][int(key)]
        records=tools[r['state']]
        def agrees(t):
            s=t['system']
            try:
                data,_=json.JSONDecoder().raw_decode(s[s.index('[{'):])
            except ValueError:
                return False
            return p['names']==[m['name'] for m in data] and t['conversations'][1]['value'].strip().startswith('['+name+'(') and [m['description'].strip() for m in data]==list(q['criteria'].values())
        assert any(agrees(t) for t in records)
def lexical(r):
    gold=r['expected']['q'];criteria=r['questions']['q']['criteria'];query=words(r['state'])
    scores={k:len(query & words(v)) for k,v in criteria.items()}
    winners=[k for k,v in scores.items() if v==max(scores.values())]
    return (int(gold in winners)/len(winners),len(winners)>1,1/len(criteria))
report=json.loads((dst/'medicao.json').read_text())
hold=load(dst/'reserva-fontes-novas.jsonl.gz');answer={}
for k in ('wands','toolace'):
    rows=[r for r in hold if r['id'].startswith(k+'-')]
    a,b,c=zip(*(lexical(r) for r in rows))
    answer[k]={'n':len(rows),'grupos':len({r['group'] for r in rows}),'acerto_lexical':sum(a)/len(a),'empates':sum(b),'uniforme':sum(c)/len(c)}
for r in hold:check(r)
for m,v in report['modelos'].items():
    p=dst/(m+'-C4.jsonl.gz'); data=load(p)
    assert sha(p)==v['sha256'] and len(set(r['id'] for r in data))==len(data)==v['decisoes']
    for r in data:check(r)
    oldg={r['group'] for r in hold if r['id'].startswith('wands-')}
    newg={r['group'] for r in data if r['id'].startswith('wands-')}
    assert not oldg & newg
    pids={p for r in hold if r['id'].startswith('wands-') for p in r['provenance']['products']}
    trainids={p for r in data if r['id'].startswith('wands-') for p in r['provenance']['products']}
    assert not pids & trainids
    answer[m]=dict(conferidos=len(data),wands_consultas=len(newg),instrumento='jsonl',novos_pares_wands=sum(r['id'].startswith('wands-') for r in data))
(dst/'conferencia.json').write_text(json.dumps(answer,ensure_ascii=False,indent=2)+'\n')
print(answer)
