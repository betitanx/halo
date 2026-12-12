from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import re
import sys
import unicodedata
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'en-ptbr/deps'))
import pycld2

def norm(text):
    return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',text).casefold()))

def localized_bytes(row):
    return (json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()

non_latin=re.compile(r'[\u0400-\u052f\u0600-\u06ff\u0900-\u097f\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]{3}')
@lru_cache(maxsize=40000)
def unexpected_language(s, expected):
    if not re.search(r'\s',s) and re.fullmatch(r'[A-Za-z0-9_.:#?,/=@%&+;()\-]+',s):
        return ''
    if non_latin.search(s):
        return 'nonlatin'
    # Short option labels and proper names require source provenance. CLD2 cannot assign them a dialect.
    words=re.findall(r'[^\W\d_]+',s)
    if len(words)<4:return ''
    clean=' '.join(words)
    ok,_,probs=pycld2.detect(clean,isPlainText=True)
    if ok:
        for _,lang,pct,_ in probs:
            if lang not in (expected,'un') and (pct>=70 or (pct>=15 and len(clean)*pct/100>=40)):
                return lang
    return ''

# Confirm Brazilian grammar against source-backed questions with foreign proper names and titles.
pt_construction=re.compile(r'\b(quant[oa]s?|quais?|qual|quem|onde|quando|foi|eram?|é|são|está|existem|maior|mais|antes|depois|venceu|nasceu|morreu|não|que número|os títulos|se apresentou|joga|chegou|esteve|serviu|desenvolveu?|cantou|fundou|aposentou|produziu|empunha|canta|se passa|deixou|venceram|saiu|liderou|encontra-se|casou|faziam?|aparece|viajou|ultrapassou|assassinou|levou|situava|compreendem|atua|derrotou|estão|localiza|tem|teve|ganhou|fez|fica|anos|escreveu|participou|usou|dirigiu)\b',re.I)
def strings(obj):
    if isinstance(obj,str):yield obj
    elif isinstance(obj,list):
        for v in obj:yield from strings(v)
    elif isinstance(obj,dict):
        for v in obj.values():yield from strings(v)

def segments(row):
    state=row['state']
    if row['source']=='when':
        request,schema=state.split('\nAvailable tools: ',1)
        yield request.removeprefix('Request: ')
        yield from strings(json.loads(schema))
    elif row['source']=='sgd':
        for turn in state.split('\n'):
            yield turn.removeprefix('USER: ').removeprefix('SYSTEM: ')
    else:yield state
    q=row['questions']['q']
    yield q['instructions']
    yield from q['criteria'].values()

class LanguageSelection:
    def __init__(self,base):
        self.dropped=Counter()
        self.secondary=json.loads((base/'en-ptbr/secondary-languages.json').read_text())
        self.reject_ids=[]
        mt=base/'novas/mtop'
        rows=pq.read_table(mt/'train.parquet',columns=['idx','lang','intent','question']).to_pylist()
        self.english={r['idx']:r for r in rows if r['lang']=='en_XX'}
        labels=defaultdict(set)
        for r in self.english.values():labels[norm(r['question'])].add(r['intent'])
        self.ambiguous={k for k,v in labels.items() if len(v)>1}
        self.held_text=set()
        for split in ['test','validation']:
            self.held_text.update(norm(t) for t in pq.read_table(mt/(split+'.parquet'),columns=['question'])['question'].to_pylist())
        self.mintaka={x['id']:x for x in json.loads((base/'novas/mintaka/train.json').read_text())}

    def reject(self,row,reason):
        self.dropped[row['source']+'/'+reason]+=1
        self.reject_ids.append(row['id'])

    def apply(self,r):
        lang='en'
        if r['source']=='mtop':
            en=self.english.get(r['group'])
            if en is None or en['intent']!=r['expected']['q']:return self.reject(r,'missing_or_inconsistent_en')
            key=norm(en['question'])
            if key in self.held_text or key in self.ambiguous:return self.reject(r,'eval_or_ambiguous_en')
            r['state']=en['question'];r['stratum']='en_XX';r['source_id']=r['group']+'/en_XX'
            r['id']=hashlib.sha256(('colibri-extension-v1/mtop/'+r['source_id']).encode()).hexdigest()
        elif r['source']=='mintaka':
            original=self.mintaka[r['source_id']]
            mode=r['stratum'].split('/')[1]
            q=r['questions']['q']
            if mode in ('boolean','numerical') and original['translations'].get('pt'):
                lang='pt-BR';r['state']=original['translations']['pt'];r['stratum']='pt/'+mode
                q['instructions']='Escolha a resposta correta para a pergunta.'
                if mode=='boolean':q['criteria']={'yes':'Sim','no':'Não'}
                else:q['criteria']['none']='Nenhum dos números apresentados.'
            else:
                r['state']=original['question'];r['stratum']='en/'+mode
        for phrase in segments(r):
            other=unexpected_language(phrase,lang.split('-')[0])
            if not other:continue
            if lang=='pt-BR' and phrase==r['state'] and other!='nonlatin' and pt_construction.search(phrase):continue
            if r['source']=='ruletaker' and other=='sco' and ' is ' in phrase:continue
            if other!='nonlatin' and getattr(self,'secondary',{}).get(phrase)==lang.split('-')[0]:continue
            return self.reject(r,'text_'+other)
        r['language']=lang
        return r
