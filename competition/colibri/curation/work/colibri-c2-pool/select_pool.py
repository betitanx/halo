"""Select once per upstream item; balance sources, intent menus and related claim groups."""
from collections import Counter,defaultdict
import hashlib
import itertools
import json
import random
import re
import sqlite3
import unicodedata
import faiss
import numpy as np
import pyarrow.parquet as pq
from screen import HERE,WORK,OUT,SRC,ARCH,originals,norm,hv,titles,fuzz

faiss.omp_set_num_threads(2)
def read(path):
    return json.loads(path.read_bytes())
def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()
def stable(s):
    return digest('colibri-c2-90117/'+s)
def interleave(buckets):
    for row in itertools.zip_longest(*(buckets[k] for k in sorted(buckets))):
        yield from (r for r in row if r is not None)

class Vectors:
    def __init__(self):
        self.arrays=[]
        self.index={}
        for tag in ('en','translated'):
            texts=read(HERE/(tag+'-texts.json'))
            vecs=np.load(HERE/(tag+'-vecs.npy'),mmap_mode='r')
            assert len(vecs)==len(texts)
            self.index.update({s:(len(self.arrays),i) for i,s in enumerate(texts)})
            self.arrays.append(vecs)
    def __call__(self,s):
        tag,i=self.index[s]
        x=self.arrays[tag][i].astype('float32')
        return x/np.linalg.norm(x)

class Neighbors:
    def __init__(self,vecs,held=()):
        self.vecs=vecs
        self.texts=[]
        self.idx=faiss.IndexHNSWFlat(384,20,faiss.METRIC_INNER_PRODUCT)
        self.idx.hnsw.efSearch=64
        self.idx.hnsw.efConstruction=64
        held=sorted(set(held))
        if held:
            self.idx.add(np.stack([vecs(s) for s in held]));self.texts.extend(held)
    def near(self,s):
        if not self.texts:return False
        sim,ids=self.idx.search(self.vecs(s)[None,:],min(8,len(self.texts)))
        text=norm(s)
        return any(similarity>=.965 or (similarity>=.92 and fuzz.ratio(text,norm(self.texts[i]))>=85) for similarity,i in zip(sim[0],ids[0]))
    def add(self,s):
        self.idx.add(self.vecs(s)[None,:]);self.texts.append(s)

class Filter:
    def __init__(self):
        self.arch=read(HERE/'semantic-blocked.json')
        self.lex={lang:read(HERE/f'blocked-{lang}.json') for lang in ('en','pt')}
        self.lang={lang:read(HERE/f'languages-{lang}.json') for lang in ('en','pt')}
        self.counts=Counter()
        self.vec=Vectors()
    def acceptable(self,s,lang,tag):
        if self.lang[lang].get(s)!=lang or not s.strip():why='language uncertain'
        elif norm(s) in self.lex[lang]:why='overlap lexical'
        elif s in self.arch:why='overlap semantic'
        else:return True
        self.counts[(tag,why)]+=1
        return False

def typed(source,source_id,group,language,state,instruction,choices,gold,stratum,meta):
    rid=digest(source+'\n'+source_id)
    # Opaque options are assigned independently of the target.
    permutation=sorted(range(len(choices)),key=lambda i:stable(rid+'/'+str(i)))
    keys={choices[k]:str(i) for i,k in enumerate(permutation)}
    assert len(keys)==len(choices) and gold in keys
    question={'type':'choice','instructions':instruction,'criteria':{v:k for k,v in keys.items()}}
    return dict(id=rid,source=source,source_id=source_id,group=group,language=language,state=state,questions={'q':question},expected={'q':keys[gold]},stratum=stratum,provenance=meta)

def winogrande(g,w):
    held=[r['sentence'] for f in ('wino-dev.parquet','wino-test.parquet') for r in pq.read_table(SRC/f).to_pylist()]
    nn=Neighbors(g.vec,held)
    accepted=[]
    pairs=Counter()
    for i,r in sorted(enumerate(w),key=lambda t:stable(t[1]['sentence'])):
        text=r['sentence'];opts=[r['option1'],r['option2']]
        # Many unrelated stories reuse common name pairs. Limit repeated pairs without treating them as one upstream document.
        pair=tuple(sorted(norm(s) for s in opts))
        if text.count('_')!=1 or len(set(pair))!=2 or pairs[pair]>=18:continue
        if not g.acceptable(text,'en','wino') or nn.near(text):continue
        nn.add(text);pairs[pair]+=1
        accepted.append(typed('winogrande_xl',str(i),digest(text),'en',text,'Which option correctly fills the blank?',opts,opts[int(r['answer'])-1],'cloze',dict(split='train_xl',index=i)))
        if len(accepted)==26500:break
    return accepted

def hover(g,rows):
    forbidden=hv('dev')+hv('test')
    hpheld={x.get('hpqa_id') for x in forbidden if x.get('hpqa_id')}
    theld={titles(r) for r in forbidden if titles(r)}
    extra=WORK/'colibri-continuacao-03/avaliacao/evidencia/hotpot/validation.parquet'
    hpheld.update(str(x) for x in pq.read_table(extra,columns=['id']).column('id').to_pylist())
    nn=Neighbors(g.vec,[r['claim'] for r in forbidden])
    db=sqlite3.connect(f"file:{ARCH/'artifacts/benchmark-suite/raw/hover/wiki_wo_links.db'}?mode=ro",uri=True)
    max_per_group=defaultdict(set);seen_docs=Counter();pool=[]
    buckets=defaultdict(list)
    for r in sorted(rows,key=lambda r:stable(r['uid'])):buckets[(r['num_hops'],r['label'])].append(r)
    for r in interleave(buckets):
        group=r['hpqa_id'];label=r['label'];claim=r['claim'];docs=titles(r)
        if not group or group in hpheld or not docs or docs in theld:continue
        if label in max_per_group[group] or seen_docs[docs]>=2:continue
        if not g.acceptable(claim,'en','hover') or nn.near(claim):continue
        names=sorted({t for t,_ in r['supporting_facts']})
        paragraphs=[]
        for title in names:
            row=db.execute('select text from documents where id=?',(unicodedata.normalize('NFD',title),)).fetchone()
            if not row or not row[0].strip():break
            paragraphs.append(title+'\n'+row[0].strip())
        if len(names)!=len(paragraphs):continue
        state='Claim: '+claim+'\n\nPassages:\n'+'\n\n'.join(paragraphs)
        # A conservative character screen is followed by exact native token checks on the selected rows.
        if len(state)>10000:continue
        choices=['Supported','Not supported']
        pool.append(typed('hover',r['uid'],group,'en',state,'Do the supplied passages support the whole claim?',choices,choices[label=='NOT_SUPPORTED'],str(r['num_hops'])+' hops',dict(split='train',wiki_titles=names,hpqa_id=group,label=label)))
        max_per_group[group].add(label);seen_docs[docs]+=1;nn.add(claim)
    db.close()
    return pool

def translation_score(rec,vec):
    en,pt,back=(rec[k] for k in ('en','pt','back'))
    if not 4<=len(en.split())<=26 or len(pt.split())<4 or norm(pt)==norm(en):return -1.
    if re.findall(r'\d+',en)!=re.findall(r'\d+',pt):return -1.
    if re.search(r'\b(telemóvel|autocarro|comboio|ecrã|ficheiro|morada|faturas? electrónicas?|tuas?|teus?|vosso|vossa|estás|podes|queres|poderias|sabeis|poderíeis)\b',pt,re.I):return -1.
    if bool(re.search(r"\b(no|not|don't|can't|never|without|cannot)\b",en,re.I))!=bool(re.search(r"\b(no|not|don't|can't|never|without|cannot)\b",back,re.I)):return -1.
    v=vec(en)
    return min(float(v@vec(pt)),float(v@vec(back)))

def clinc(g,c,review_inputs=False):
    en_labels=read(SRC/'domains.json'); pt_labels=read(HERE/'menus_pt.json')
    assert set(en_labels)==set(pt_labels)
    owner={label:domain for domain,labels in en_labels.items() for label in labels}
    assert len(owner)==150 and all(len(set(pt_labels[d]))==len(en_labels[d])==15 for d in en_labels)
    held=[r[0] for k in ('val','test','oos_val','oos_test') for r in c[k]]
    held.extend(pq.read_table(HERE/'clinc-test-pt.parquet',columns=['text_pt'])['text_pt'].to_pylist())
    nn=Neighbors(g.vec,held)
    mt=[json.loads(l) for l in (HERE/'translations.jsonl').read_text().splitlines()]
    veto=set(read(HERE/'pt-rejected.json')) if (HERE/'pt-rejected.json').exists() else set()
    candidates=defaultdict(list)
    for r in mt:
        if r['en'] in veto or not g.acceptable(r['en'],'en','clinc-pt-source') or not g.acceptable(r['pt'],'pt','clinc-pt'):continue
        if r['intent'] in ('translate','spelling','rollover_401k','w2','routing','whisper_mode','maybe','no','yes','mpg','apr','carry_on','jump_start','plug_type','update_playlist','what_song','direct_deposit','order_checks','do_you_have_pets'):continue
        if re.search(r'\b(?:target|hawaiian|barclay|cheese ?cake|cheese cake|black bear diner|american airlines|united airlines|spirit airlines|wells fargo|capital one|chase|amazon|apple|starbucks)\b',r['en'],re.I):continue
        if re.search(r'no alvo|relatar cargas|reportar cargas|saltar iniciando|loja do carro|apague um pouco|plug-in|que .* será$|devo perguntar-lhe sobre|como você vai sobre|livros de cheque|desligue minha conta|\b(?:as|às|para) [a-z]+ [0-9]+o?$',r['pt'],re.I):continue
        score=translation_score(r,g.vec)
        if score>=.86:candidates[r['intent']].append((score,r))
    for a in candidates.values():a.sort(key=lambda e:(-e[0],stable(e[1]['en'])))
    if review_inputs:
        rows=[dict(uid=digest(norm(r['en'])),en=r['en'],pt=r['pt'],intent=r['intent'])
              for group in candidates.values() for score,r in group[:36]]
        (HERE/'review-inputs.json').write_text(json.dumps(rows,ensure_ascii=False))
        return len(rows)
    allowed=set(read(HERE/'pt-accepted.json'))
    candidates={intent:[(score,r) for score,r in group if digest(norm(r['en'])) in allowed]
                for intent,group in candidates.items()}
    raw=[];used=set()
    for score,r in interleave(candidates):
        if norm(r['en']) in used or nn.near(r['en']) or nn.near(r['pt']):continue
        nn.add(r['en']);nn.add(r['pt']);used.add(norm(r['en']))
        raw.append((r['en'],r['pt'],r['intent'],'pt-BR',score))
        if len(raw)==2000:break
    pt_count=len(raw)
    buckets=defaultdict(list)
    for text,label in c['train']+c['oos_train']:buckets[label].append(text)
    stream_by_intent={k:sorted(((t,k) for t in v),key=lambda x:stable(x[0])) for k,v in buckets.items()}
    for text,label in interleave(stream_by_intent):
        if norm(text) in used or not g.acceptable(text,'en','clinc-en') or nn.near(text):continue
        nn.add(text);used.add(norm(text));raw.append((text,text,label,'en',None))
        if len(raw)==9800:break
    result=[]
    for en,text,label,language,quality in raw:
        origin=owner.get(label)
        domain=origin
        # A fifth of in-scope examples deliberately gets another service's real menu.
        if origin is None or int(stable('neg/'+en)[:12],16)%5==0:
            domains=sorted(d for d in en_labels if d!=origin)
            domain=domains[int(stable('menu/'+en)[:12],16)%len(domains)]
        assert domain
        keys=en_labels[domain]+['oos']
        key=label if label in keys else 'oos'
        if language=='pt-BR':
            choices=pt_labels[domain]+['fora do escopo deste menu']
            instruction='Escolha a intenção que melhor corresponde ao pedido ou indique que ele está fora do escopo deste menu.'
        else:
            choices=[k.replace('_',' ') for k in en_labels[domain]]+['out of scope for this menu']
            instruction='Choose the best intent from this service menu, or indicate that the request is out of scope.'
        source_id=digest(norm(en))
        meta=dict(split='oos_train' if label=='oos' else 'train',original_en=en,intent=label,menu_domain=domain,scope='in_menu' if key!='oos' else 'out_of_menu' if label!='oos' else 'genuine_oos')
        if quality is not None:meta['translation_similarity']=round(quality,5)
        result.append(typed('clinc150_oos',source_id,source_id,language,text,instruction,choices,choices[keys.index(key)],domain,meta))
    return result,pt_count
def main():
    g=Filter();w,h,c=originals()
    a=winogrande(g,w);print('Wino',len(a),flush=True)
    b=hover(g,h);print('HoVer',len(b),flush=True)
    cl,pt=clinc(g,c);print('CLINC',len(cl),pt,flush=True)
    # Apply the initial targets, then fill from unique eligible examples of the same sources.
    ca=min(20000,len(a));cb=min(12000,len(b));cc=min(6000,len(cl))
    budget=38000-ca-cb-cc
    inc=min((budget+1)//2,len(a)-ca);ca+=inc;budget-=inc
    inc=min(budget,len(cl)-cc);cc+=inc;budget-=inc
    ca+=min(budget,len(a)-ca)
    pool=a[:ca]+b[:cb]+cl[:cc]
    assert len({r['id'] for r in pool})==len(pool)
    pool.sort(key=lambda r:stable('passage/'+r['id']))
    with (HERE/'selection.jsonl').open('w') as f:
        for r in pool:f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
    (HERE/'selection-summary.json').write_text(json.dumps(dict(available={'wino':len(a),'hover':len(b),'clinc':len(cl)},chosen={'wino':ca,'hover':cb,'clinc':cc},pt=pt,rejections={f'{x}/{y}':n for (x,y),n in g.counts.items()}),indent=2))
if __name__=='__main__':main()
