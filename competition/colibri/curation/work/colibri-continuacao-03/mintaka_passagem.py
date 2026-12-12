from pathlib import Path
import json,re,random
# Reuse the converters, native canonicalization, and screening implementation of the joint pool.
mod=Path(__file__).with_name('passagem_unica.py')
code=mod.read_text()
env={'__file__':str(mod)}
exec(compile(code.split('# True parallel')[0],str(mod),'exec'),env)
globals().update({k:v for k,v in env.items() if not k.startswith('__')})
p=RAW/'mintaka'
def variants(r):
    return {'en':r['question'],**{k:v for k,v in r['translations'].items() if v}}
reserved={norm(v) for split in ['dev','test'] for r in json.loads((p/(split+'.json')).read_text()) for v in variants(r).values()}
temporal=re.compile(r'\b(current(?:ly)?|now|today|still|to date|so far|latest|at present|this year|most recent|as of now|all time)\b',re.I)
for r in json.loads((p/'train.json').read_text()):
    sid=r['id']; options=variants(r); texts=list(options.values())
    if any(norm(v) in reserved for v in texts) or temporal.search(r['question']):continue
    gold=r['answer']; vals=gold['answer']
    if not isinstance(vals,list) or len(vals)!=1:continue
    value=vals[0]; mode=gold['answerType']; rng=random.Random(sha('mintaka:'+sid))
    lang=rng.choice(sorted(options))
    if mode=='boolean' and type(value) is bool:
        opts={'yes':'Yes','no':'No'}; target='yes' if value else 'no'
    elif mode=='numerical' and type(value) is int and 0<=value<=10000 and gold['mention'].strip().replace(',','')==str(value):
        offsets=rng.sample([i for i in range(-10,11) if i and value+i>=0],4)
        omit=rng.randrange(8)==0
        values=sorted([value+o for o in offsets[:3]]+([value+offsets[3]] if omit else [value]))
        opts={str(v):str(v) for v in values};opts['none']='None of the listed numbers.'
        target='none' if omit else str(value)
    elif mode=='entity' and r['complexityType']=='comparative' and isinstance(value,dict):
        entities={e['name']:e['mention'] for e in r['questionEntity'] if e['entityType']=='entity' and isinstance(e.get('name'),str) and e['name'].startswith('Q') and e['mention'] and e['mention'] in r['question']}
        if len(entities)!=2 or value['name'] not in entities or len({norm(t) for t in entities.values()})!=2:continue
        opts={k:v for k,v in entities.items()};target=value['name'];lang='en'
    else:continue
    add('mintaka',sid, sid,lang+'/'+mode,options[lang],'Choose the answer to the question.',opts,target,options[lang],texts)
# Screen last extension against the previous external selection as well as the original package and evaluation data.
scan=code[code.index('matcher='):code.index("writegz(BASE/'passagem-limpa.gz'")]
scan=scan.replace("assert scanned['parent_train']", "for r in loadgz(BASE/'passagem-limpa.gz'):screen(pack([r['state'],r['questions']]),'external_so_far')\nassert scanned['parent_train']")
exec(compile(scan,str(mod),'exec'),globals())
writegz(BASE/'mintaka-limpa.gz',sorted(srows,key=lambda r:r['id']))
(BASE/'mintaka-auditoria.json').write_text(json.dumps({'candidates':len(candidates),'filtered':len(hits),'retained':len(srows),'screened':scanned,'hits':{k:len(v) for k,v in blocked.items()}},indent=2))
print(len(srows),len(hits),flush=True)
