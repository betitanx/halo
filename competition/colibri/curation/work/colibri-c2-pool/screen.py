"""Screen source prompts using exact text and rare high-similarity spans in held-out inputs."""
from collections import Counter,defaultdict
from pathlib import Path
import csv
import gzip
import json
import re
import sys
import unicodedata
import ahocorasick
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
OUT=WORK.parent/'outputs'
SRC=WORK/'colibri-c2-estudo'
ARCH=WORK/'colibri-public-rebuild'
HV=ARCH/'artifacts/benchmark-suite/raw/repos/cand-hover/data/hover'
sys.path.append(str(HERE/'fuzzy'))
from rapidfuzz import fuzz

def norm(s):
    return ' '.join(re.findall(r'[\w]+',unicodedata.normalize('NFKC',s).casefold()))
def stream(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf8') as f:
        for line in f:
            yield json.loads(line)
def leaves(v):
    if isinstance(v,str):yield v
    elif isinstance(v,dict):
        for x in v.values():yield from leaves(x)
    elif isinstance(v,list):
        for x in v:yield from leaves(x)
def hv(split):
    return json.loads((HV/f'hover_{split}_release_v1.1.json').read_bytes())
def titles(r):
    return tuple(sorted({norm(t) for t,_ in r.get('supporting_facts',[])}))
def originals():
    return pq.read_table(SRC/'wino.parquet').to_pylist(),hv('train'),json.loads((SRC/'clinc.json').read_bytes())
def source_texts():
    w,h,c=originals()
    return {'wino':{norm(r['sentence']) for r in w},'hover':{norm(r['claim']) for r in h},'clinc':{norm(r[0]) for r in c['train']+c['oos_train']}}
def historical():
    for b in pq.ParquetFile(OUT/'colibri-2b-treino.parquet').iter_batches(columns=['prompt']):
        for s in b[0].to_pylist():yield 'original',s
    for tag,files in [
        ('C1',[OUT/'colibri-continuacao-public-03/decisoes-passagem-unica.jsonl.gz']),
        ('Public03',sorted((ARCH/'suite-0.3').glob('*rows.jsonl.gz'))),
        ('external',[WORK/'colibri-six-panel/common-panel.jsonl',*(WORK/'colibri-expanded'/name for name in ('expanded.gz','rss.gz','dev.gz','reserve.gz')),WORK/'colibri-regras-br/inputs.jsonl',WORK/'colibri-menu-impresso/inputs.jsonl',*(WORK/'colibri-piloto-professor-focal'/name for name in ('test.jsonl','test-focal.jsonl','test-retention.jsonl')),WORK/'colibri-c2-evidencia/inputs.jsonl'])]:
        for f in files:
            for r in stream(f):
                for k in ('state','question','questions','premise','hypothesis'):
                    for text in leaves(r.get(k)):yield tag,text
    for r in pq.read_table(WORK/'colibri-c2-evidencia/assin2-test.parquet').to_pylist():
        for k in ('premise','hypothesis'):yield 'external',r[k]
    for f in (WORK/'colibri-c2-evidencia').glob('*.tsv'):
        with f.open() as stream_tsv:
            for r in csv.DictReader(stream_tsv,delimiter='\t'):
                for key,value in r.items():
                    if key!='gold_label':yield 'external',value
    # The published Portuguese CLINC mirror contains test only.
    for r in pq.read_table(HERE/'clinc-test-pt.parquet').to_pylist():
        for k in ('text','text_pt'):yield 'localized_test',r[k]
    for name in ('wino-dev.parquet','wino-test.parquet'):
        for r in pq.read_table(SRC/name).to_pylist():yield 'own_holdout',r['sentence']
    for r in hv('dev')+hv('test'):yield 'own_holdout',r['claim']
    cl=json.loads((SRC/'clinc.json').read_bytes())
    for k in ('val','test','oos_val','oos_test'):
        for s,_ in cl[k]:yield 'own_holdout',s

def grams(s):
    words=s.split()
    if len(words)<6:return ()
    width=4 if len(words)<11 else 5
    return tuple(dict.fromkeys(' '.join(words[k:k+width]) for k in range(len(words)-width+1)))

def index(phrases):
    full=ahocorasick.Automaton()
    freq=Counter(g for s in phrases for g in grams(s))
    buckets=defaultdict(list)
    for s in sorted(phrases):
        if not s:continue
        full.add_word(' '+s+' ',s)
        anchors=sorted(grams(s),key=lambda g:(freq[g],g))
        for g in anchors[:2]:
            if freq[g]<=12:buckets[g].append(s)
    full.make_automaton()
    approx=ahocorasick.Automaton()
    for g,items in buckets.items():approx.add_word(' '+g+' ',(len(g),items))
    approx.make_automaton()
    return full,approx

def scan(phrases):
    full,approx=index(phrases)
    blocked={};counts=Counter()
    for tag,txt in historical():
        hay=' '+norm(txt)+' '
        counts[tag]+=1
        for _,s in full.iter(hay):
            if s not in blocked:blocked[s]=[tag,'exact']
        for end,(n,items) in approx.iter(hay):
            for s in items:
                if s in blocked:continue
                # Compare the aligned prefix span and allow modest insertion/deletion.
                anchor=hay[end-n:end]
                start=end-n-s.find(anchor)
                window=hay[max(0,start-12):min(len(hay),start+len(s)+13)]
                if fuzz.partial_ratio(s,window,score_cutoff=91)>=91:
                    blocked[s]=[tag,'near']
    return blocked,counts

if __name__=='__main__':
    source=source_texts()
    blocked,counts=scan(set.union(*source.values()))
    out=HERE/'blocked-en.json'
    out.write_text(json.dumps(blocked,ensure_ascii=False))
    print({k:len(set(blocked)&terms) for k,terms in source.items()},dict(counts),flush=True)
    (HERE/'screen-en.json').write_text(json.dumps({'lengths':counts,'removed':{k:dict(Counter('/'.join(blocked[t]) for t in terms if t in blocked)) for k,terms in source.items()}},indent=2))
