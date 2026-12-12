"""Build the single, paired continuation epoch from the pinned public training files."""
from pathlib import Path
import collections, gzip, hashlib, json, re, unicodedata, zipfile
import ahocorasick
import pyarrow.parquet as pq

BASE = Path(__file__).resolve().parent
WORK = BASE.parent
OUT = WORK.parent / 'outputs'
DEST = OUT / 'colibri-continuacao-public-03'
RAW = BASE / 'novas'
C = collections.Counter
groups = collections.defaultdict
def norm(s):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', s).casefold()))
def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()
def pack(o):
    return json.dumps(o, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
def loadgz(p):
    with gzip.open(p,'rt') as f:
        yield from map(json.loads,f)
def table(path):
    for b in pq.ParquetFile(path).iter_batches(batch_size=4096):
        yield from b.to_pylist()
def parquet(source,split):
    return next((RAW/source).rglob(split+'*.parquet'))
def writegz(file,lines):
    with file.open('wb') as out, gzip.GzipFile(filename='',fileobj=out,mode='wb',mtime=0,compresslevel=4) as stream:
        for row in lines:
            stream.write((pack(row)+'\n').encode())

candidates = []
used = set()
def add(src,sid,group,stratum,state,question,opts,gold,identity,anchors):
    identity=norm(identity)
    if not identity or identity in used or len(opts)<2 or gold not in opts:
        return
    used.add(identity)
    r=dict(id=sha('colibri-extension-v1/'+src+'/'+sid),source=src,source_id=sid,group=group,stratum=stratum,
           state=state,questions={'q':{'type':'choice','instructions':question,'criteria':opts}},expected={'q':gold})
    candidates.append((r,anchors))

# True parallel translations share idx. The choice of language depends only on that ID and its available variants.
mt=list(table(parquet('mtop','train')))
held_ids=set()
held_text=set()
for split in ['test','validation']:
    for r in table(parquet('mtop',split)):
        held_ids.add(r['idx']);held_text.add(norm(r['question']))
catalogue={i:i.removeprefix('IN:').replace('_',' ').lower() for i in sorted({r['intent'] for r in mt})}
mtgroups=groups(list)
for r in mt:
    if r['idx'] not in held_ids and norm(r['question']) not in held_text: mtgroups[r['idx']].append(r)
for idx,v in mtgroups.items():
    # Prevent ambiguity when annotators disagree about the root label across translations.
    if len({r['intent'] for r in v})!=1: continue
    r=min(v,key=lambda r:sha(idx+'/'+r['lang']))
    add('mtop',idx+'/'+r['lang'],idx,r['lang'],r['question'],'Which top-level assistant intent describes this request?',catalogue,r['intent'],r['question'],[r['question']])
del mt,mtgroups
print('MTOP',len(candidates),flush=True)

# Only gold strings that occur in the same scenario are candidates. Ambiguous and evaluation scenarios are held out.
rop=groups(list)
held_situations={norm(r['situation']) for split in ['test','validation'] for r in table(parquet('ropes',split))}
held_questions={norm(r['question']) for split in ['test','validation'] for r in table(parquet('ropes',split))}
for r in table(parquet('ropes','train')):
    if norm(r['situation']) not in held_situations:rop[r['situation'],r['background']].append(r)
for (scenario,back),records in rop.items():
    valid={}
    for r in records:
        ans={norm(x):x.strip() for x in r['answers']['text'] if x.strip()}
        if len(ans)==1:
            k,a=next(iter(ans.items()))
            if k and (' '+k+' ') in (' '+norm(scenario)+' '):valid.setdefault(k,a)
    if len(valid)!=2:continue
    ordered=sorted(valid)
    opts={str(i):valid[k] for i,k in enumerate(ordered)}
    for r in sorted(records,key=lambda r:sha(r['id']))[:4]:
        ans={norm(t) for t in r['answers']['text']}
        if len(ans)!=1 or not ans<=valid.keys() or norm(r['question']) in held_questions:continue
        add('ropes',r['id'],sha(norm(scenario)),'two_entities',back+'\n\n'+scenario,r['question'],opts,str(ordered.index(next(iter(ans)))),scenario+' '+r['question'],[r['question'],scenario])
print('ROPES',len(candidates),flush=True)

# Cap two distinct claims per theory, at most one per label; exclude eval theories, including reordered sentences.
def theory(s):
    parts=sorted(norm(x) for x in s.split('.') if norm(x))
    return sha('|'.join(parts))
held=set()
for split in ['dev','test']:
    held.update(theory(s) for s in set(pq.read_table(parquet('ruletaker',split),columns=['context'])['context'].to_pylist()))
rt=groups(dict)
for r in table(parquet('ruletaker','train')):
    if r['config'] not in {'depth-1','depth-2','depth-3','depth-5','NatLang'}:continue
    group=theory(r['context'])
    if group in held:continue
    gold=r['label']
    rank=sha(group+'/'+r['question'])
    if gold not in rt[group] or rank<rt[group][gold][0]:rt[group][gold]=rank,r
ruopts={'yes':'The claim follows from the stated facts and rules.','no':'The claim does not follow from the stated facts and rules.'}
for group, items in rt.items():
    for label,(sid,r) in items.items():
        add('ruletaker',sid,group,r['config']+'/'+label,r['context'],'Does this claim follow? '+r['question'],ruopts,'yes' if label=='entailment' else 'no',r['context']+' '+r['question'],[r['context']])
del rt
print('RuleTaker',len(candidates),flush=True)

with zipfile.ZipFile(RAW/'sgd/source.zip') as z:
    root=z.namelist()[0].split('/')[0]+'/'
    assert root+'train/schema.json' in z.namelist()
    schema=json.load(z.open(root+'train/schema.json'))
    sc={s['service_name']:s for s in schema}
    held_utterances=set()
    def dialogues(split):
        for n in sorted(z.namelist()):
            if n.startswith(root+split+'/dialogues_') and n.endswith('.json'):
                yield from json.load(z.open(n))
    for split in ['dev','test']:
        for d in dialogues(split):
            held_utterances.update(norm(t['utterance']) for t in d['turns'] if t['speaker']=='USER')
    for d in dialogues('train'):
        turns=d['turns']
        eligible=[]
        for i,t in enumerate(turns):
            if t['speaker']!='USER' or len(t['frames'])!=1 or norm(t['utterance']) in held_utterances:continue
            fr=t['frames'][0]; svc=fr['service']; intent=fr['state']['active_intent']
            sid=d['dialogue_id']+'/'+str(i);eligible.append((sha(sid),sid,i,svc,intent))
        for _,sid,i,svc,intent in sorted(eligible)[:4]:
            ss=sc[svc]
            choices={intent_desc['name']:intent_desc['description'] for intent_desc in ss['intents']}
            choices['NONE']='There is no active intent for this service.'
            schema_text='\n'.join(s['name']+' — '+s['description'] for s in ss['slots'])
            dialogue='\n'.join(t['speaker']+': '+t['utterance'] for t in turns[:i+1])
            state='Service: '+svc+' — '+ss['description']+'\nFields used by this service:\n'+schema_text+'\nConversation:\n'+dialogue
            user_text=turns[i]['utterance']
            # Full conversational prefix plus a substantial latest request protects matches across renderings.
            anchors=[turns[0]['utterance']] if i==0 else [' '.join(t['utterance'] for t in turns[max(0,i-2):i+1])]
            if len(norm(user_text).split())>=8:anchors.append(user_text)
            add('sgd',sid,d['dialogue_id'],svc+'/'+intent,state,'Which intent is active for this service at the final user turn?',choices,intent,dialogue,anchors)
assert any(x['source']=='sgd' for x,a in candidates)
print('candidate sources',C(x['source'] for x,a in candidates),flush=True)

# Compare source text, never gold labels. Short utterances match whole normalized spans; for long texts use anchors.
matcher=ahocorasick.Automaton(); owners=groups(list)
for i,(_,pieces) in enumerate(candidates):
    keys=set()
    for p in pieces:
        words=norm(p).split()
        if not words:continue
        if len(words)<=13:keys.add(' '.join(words));continue
        for start in (0,(len(words)-13)//2,len(words)-13):
            keys.add(' '.join(words[start:start+13]))
    for k in keys:owners[' '+k+' '].append(i)
for k,items in owners.items():matcher.add_word(k,items)
matcher.make_automaton()
del owners
blocked=groups(set);scanned=C()
def screen(s,tag):
    scanned[tag]+=1
    for _,items in matcher.iter(' '+norm(s)+' '):blocked[tag].update(items)
for file in sorted((WORK/'colibri-public-rebuild/suite-0.3').glob('*rows.jsonl.gz')):
    for r in loadgz(file):
        screen(pack([r.get('state',''),r.get('questions',{})]),'public_03')
for name in ['expanded','rss','reserve','dev']:
    for r in loadgz(WORK/'colibri-expanded'/(name+'.gz')):screen(pack([r.get('state',''),r.get('questions',{})]),'panels')
core=list(loadgz(DEST/'decisoes-c1.jsonl.gz'))
for r in core:screen(pack([r['state'],r['questions']]),'previous_selection')
for batch in pq.ParquetFile(OUT/'colibri-2b-treino.parquet').iter_batches(batch_size=2048,columns=['prompt']):
    for t in batch.column(0).to_pylist():screen(t,'parent_train')
assert scanned['parent_train']==888200 and scanned['public_03']==158028
hits=set().union(*blocked.values())
srows=[r for i,(r,_) in enumerate(candidates) if i not in hits]
writegz(BASE/'passagem-limpa.gz',sorted(srows,key=lambda r:r['id']))
audit={'scanned':scanned,'candidates':C(r['source'] for r,_ in candidates),'screened_out':{k:C(candidates[i][0]['source'] for i in v) for k,v in blocked.items()},'after_screen':C(r['source'] for r in srows)}
(BASE/'passagem-auditoria.json').write_text(json.dumps(audit,indent=2))
print(audit,flush=True)
