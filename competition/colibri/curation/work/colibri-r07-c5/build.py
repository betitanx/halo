"""Freeze native C5 epoch and development sources before comparing either pilot."""
from pathlib import Path
import collections, gzip, hashlib, json, random, re, sys, unicodedata
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer
D=Path(__file__).resolve().parent
W=D.parent
ROOT=W.parent
OUT=ROOT/'outputs/colibri-r07-c5'
E=W/'colibri-c4-oficiais/avaliacao'
sys.path.insert(0,str(ROOT/'outputs/colibri-entrega/Colibri-4B'))
import joint_schema_model as clef
from clef_predict import encode_request
def dump(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def sha(b):return hashlib.sha256(b).hexdigest()
def fh(p):return sha(p.read_bytes())
def norm(s):
    s=s if isinstance(s,str) else dump(s)
    return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold()))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def emit(family,source,lang,group,state,q,gold):
    return dict(id=sha(dump([source,group,state,q]).encode()),family=family,source=source,lang=lang,group=str(group),state=state,q=q,gold=str(gold))
def question(kind,instructions,criteria):return dict(type=kind,instructions=instructions,criteria=criteria)
def pickrows(rows):
    rows=list(rows)
    rng.shuffle(rows)
    return rows
rng=random.Random(510072)
menus={k:v for k,v in zip('alarm audio calendar cooking datetime email general iot lists music news play qa recommendation social takeaway transport weather'.split(),'alarms and wake-up reminders|sound controls and volume|calendar appointments and events|recipes and kitchen instructions|date time and time zones|email messages and inbox|general assistant interaction|connected home devices|personal lists|music information and preferences|news and headlines|playing media or games|general knowledge questions|suggestions for places or activities|social network posts|ordering prepared food|journeys and transportation|weather conditions and forecasts'.split('|'),strict=True)}
emotion='admiration amusement anger annoyance approval caring confusion curiosity desire disappointment disapproval disgust embarrassment excitement fear gratitude grief joy love nervousness optimism pride realization relief remorse sadness surprise neutral'.split()
def external(dev):
    ms=[r for r in map(json.loads,(D/'massive-en.jsonl').open()) if r['partition']==('dev' if dev else 'train')]
    for i,r in enumerate(pickrows(ms)):
        yield emit('intencao','MASSIVE','en',r['id'],r['utt'],question('choice','Which scenario best matches the request?',menus),r['scenario'])
    for i,r in enumerate(pickrows(pq.read_table(D/('emotions-validation.parquet' if dev else 'emotions-train.parquet')).to_pylist())):
        valid=[emotion[k] for k in r['labels']]
        if not valid or len(r['text'].split())<4:continue
        if i%2 and len(valid)==1:
            gold=valid[0]
            alts=sorted(set(rng.sample([e for e in emotion if e!=gold],7)+[gold]))
            q=question('choice','Which emotion best describes the writer?',dict(zip(alts,alts)))
        else:
            target=rng.choice(valid) if i%5==0 else rng.choice(emotion)
            gold=str(target in valid).lower()
            q=question('noul','Does the writer express '+target+'?',{'false':'No','true':'Yes'})
        yield emit('emocao','GoEmotions','en',r['id'],r['text'],q,gold)
pt_intents={
'transporte':('Qual ônibus passa perto de {}?|Preciso de uma rota de bicicleta até {}.|Veja quando sai o próximo trem para {}.','a estação central|o parque do bairro|a feira municipal|o mercado novo|a rodoviária|o museu da praça|a biblioteca|o terminal sul|a praia do Sol|o centro esportivo'),
'clima':('Vai chover perto de {}?|Estou indo para {} e preciso saber se levo guarda-chuva.|Confira a previsão do tempo para {}.','Recife|Campinas|Itabuna|Curitiba|Natal|Fortaleza|Maceió|Palmas|Belém|Goiânia'),
'agenda':('Marque {} na agenda para amanhã.|Mude o horário de {} no meu calendário.|Tenho algum conflito de horário com {}?','a reunião do conselho|a oficina de cerâmica|o almoço com a equipe|a visita ao museu|o encontro da escola|a roda de leitura|o plantão de dúvidas|o ensaio do coral|a consulta de rotina|a entrega dos livros'),
'lista':('Adicione {} à lista de compras.|Já risquei {} da lista?|Retire {} da minha lista do mercado.','leite|banana|farinha de mandioca|feijão|sabão em pó|mamão|queijo minas|milho|arroz integral|laranja'),
'casa':('Apague a luz de {}.|A tomada inteligente de {} está ligada?|Diminua a intensidade da lâmpada de {}.','casa|minha sala|minha varanda|minha cozinha|minha garagem|minha oficina|minha lavanderia|minha biblioteca|minha despensa|minha copa'),
'noticias':('Quais as manchetes sobre {}?|Leia a reportagem mais recente sobre {}.|Saiu alguma notícia sobre {}?','transporte público|festas juninas|o campeonato estadual|a restauração do teatro|economia local|o festival de cinema|educação infantil|a exposição de arte|música brasileira|projetos de leitura')}
pt_emotions={'alegria':['Saí sorrindo e quis comemorar com todo mundo.','Foi uma felicidade enorme poder participar.','Fiquei radiante quando soube do resultado.'],'medo':['Fiquei com medo do que poderia acontecer.','Senti um frio na barriga e procurei um lugar seguro.','O que ouvi me deixou com pavor.'],'tristeza':['Fiquei tão para baixo que voltei em silêncio.','Senti uma tristeza funda quando tudo terminou.','Deu vontade de chorar pelo que perdemos.'],'raiva':['Aquilo me revoltou, bati a porta ao sair.','A injustiça me deixou furioso.','Fiquei indignada com o que fizeram.'],'gratidão':['Agradeci a quem me ajudou, fez toda a diferença.','Fiz questão de escrever um bilhete de agradecimento.','Sou muito grata pelo apoio que recebi.'],'surpresa':['Eu jamais teria imaginado esse desfecho.','Fiquei de queixo caído quando contaram.','Ninguém me avisou, foi totalmente inesperado.']}
def authored_pt():
    for key,(verbs,places) in pt_intents.items():
        for v in verbs.split('|'):
            for p in places.split('|'):
                yield emit('intencao','autoral-pt-intencao','pt-BR',v,v.format(p),question('choice','Qual é o tema principal do pedido?',{x:x for x in pt_intents}),key)
    occasions='reunião de equipe|oficina de sábado|viagem de volta|assembleia do bairro|partida de domingo|entrevista de manhã|aula de música|visita à escola|entrega do projeto|estreia da peça'.split('|')
    for key,phrases in pt_emotions.items():
        for phrase in phrases:
            for p in occasions:
                state='Depois da '+p+', contei como me senti. '+phrase
                ask=rng.choice(list(pt_emotions)) if rng.random()<.6 else key
                yield emit('emocao','autoral-pt-emocao','pt-BR',phrase,state,question('noul','A pessoa expressa '+ask+'?',{'false':'Não','true':'Sim'}),str(ask==key).lower())
def records(family,n):
    sites='Aurora Brisa Cobre Duna Estrela Figueira Garoa Horizonte Ipê Jatobá Luar Maré Nuvem Oliva Pedra Quartzo'.split()
    agents='Alba Bia Caio Dani Eva Fábio Gabi Hugo Iara José Kátia Lia Mira Nara Olga Paulo Raul Sandra'.split()
    for i in range(n):
        pt=i%2==0
        site,other=rng.sample(sites,2)
        a,b,c=rng.sample(agents,3)
        if family=='evidencia':
            docs=rng.sample(['A','B','C','D'],3)
            date,prior=sorted(rng.sample(range(1,29),2),reverse=True)
            facts=[(f'{a}: inspeção presencial de {site} no dia {date}, assinada.' if pt else f'{a}: signed field inspection at {site} on day {date}.'),
                   (f'{b}: previsão de vistoria de {site} no dia {date}.' if pt else f'{b}: plan for an inspection at {site} on day {date}.'),
                   (f'{c}: expediente assinado sobre {other} no dia {prior}.' if pt else f'{c}: signed record concerning {other} on day {prior}.')]
            available=i%3!=0
            if not available:facts[0]=f'{a}: proposta para {site} no dia {date}.' if pt else f'{a}: proposal for {site} on day {date}.'
            state='\n'.join(pickrows([d+' — '+s for d,s in zip(docs,facts)]))
            instruction=(f'Qual documento atesta que a vistoria em {site} ocorreu no dia {date}?' if pt else f'Which document confirms that the inspection at {site} took place on day {date}?')
            if i%4==0:
                q=question('noul',instruction.replace('Qual documento atesta','Algum documento atesta').replace('Which document confirms','Does any document confirm'),{'false':'Não' if pt else 'No','true':'Sim' if pt else 'Yes'})
                gold=str(available).lower()
            else:
                q=question('choice',instruction,dict([(d,('Documento ' if pt else 'Document ')+d) for d in docs]+[('none','Nenhum' if pt else 'None')]))
                gold=docs[0] if available else 'none'
        else:
            num=3 if i%4<2 else 4
            categories=rng.sample(['visto','recibo','registro','foto','assinatura','lacre','data'] if pt else ['visa','receipt','log','photo','signature','seal','date'],num)
            level=rng.randrange(num+1)
            present=set(rng.sample(categories,level))
            def line(s,k):
                return s+' | '+k+' | '+(('conferido' if k in present else 'pendente') if pt else ('verified' if k in present else 'pending'))
            state='\n'.join(pickrows([line(site,k) for k in categories]+[other+' | '+rng.choice(categories)+' | '+('conferido' if pt else 'verified')]))
            intro=(f'No dossiê de {site}, quantos requisitos diferentes foram conferidos? Pendências contam zero.' if pt else f'How many distinct requirements were verified for {site}? Pending checks count as zero.')
            q=question('score',intro,[(str(j)+' de '+str(num)+' conferidos' if pt else str(j)+' of '+str(num)+' verified') for j in range(num+1)])
            gold=str(level)
        yield emit(family,'autoral-registros-'+family,'pt-BR' if pt else 'en','/'.join([site,other,a,b,c,str(i)]),state,q,gold)
def main():
    seen=set(); reserved=set()
    def states(rows):return {norm(r['state']) for r in rows}
    for file in ['final.jsonl','selecao.jsonl']:
        reserved|=states(map(json.loads,(E/'code'/file).open()))
    train=[];dev=[]
    def take(rows,n,to,block):
        for r in rows:
            k=norm(r['state'])
            if not k or k in seen or k in block:continue
            seen.add(k);to.append(r);n-=1
            if n==0:return
        raise ValueError(('insufficient rows',n))
    ex=collections.defaultdict(list)
    for r in external(True):ex[r['family']].append(r)
    for k in ('intencao','emocao'):take(ex[k],48,dev,reserved)
    pt=list(authored_pt())
    for k in ('intencao','emocao'):
        group=sorted({r['group'] for r in pt if r['family']==k})
        withheld=set(group[::3])
        take(pickrows(r for r in pt if r['family']==k and r['group'] in withheld),24,dev,reserved)
        take(pickrows(r for r in pt if r['family']==k and r['group'] not in withheld),96,train,reserved)
    # Independent validation templates and existing evaluation-only collections.
    sys.path.insert(0,str(W/'colibri-formatos-ordinais'))
    import espelhos
    for r in pickrows(espelhos.cases()):
        if sum(v['family']=='evidencia' for v in dev)>=48:break
        if r['fmt']!='prosa':continue
        take([emit('evidencia','reserva-espelhos',r['lang'],r['world'],r['state'],r['question'],r['gold'])],1,dev,set()) if norm(r['state']) not in seen else None
    ords=json.loads((W/'colibri-formatos-ordinais/amostra.json').read_bytes())
    take(pickrows(emit('ordinal','reserva-ordinal','pt-BR' if 'ASSIN' in r['task'] else 'en',r['id'],r['state'],r['q'],r['gold']) for r in ords if r['q']['type']=='score'),min(48,len({norm(r['state']) for r in ords if r['q']['type']=='score'})),dev,set())
    sel=json.loads((E/'code/gold-selecao.json').read_bytes())
    retained=collections.defaultdict(list)
    for r in map(json.loads,(E/'code/selecao.jsonl').open()):
        m=sel[r['run_id']]
        if m['task'] in ['nws-presente','nws-ausente','ret/qasc','ret/belebele']:
            key=next(iter(r['questions']))
            retained[m['task']].append(emit('retencao','reserva-'+m['task'],'original',r['run_id'],r['state'],r['questions'][key],m['key'][key]))
    for arr in retained.values():take(pickrows(arr),12,dev,set())
    ex.clear()
    for r in external(False):ex[r['family']].append(r)
    for k in ('intencao','emocao'):take(ex[k],4000,train,reserved)
    for k,n in [('evidencia',3072),('ordinal',2048)]:take(records(k,n*2),n,train,reserved)
    groups=collections.defaultdict(list)
    for r in map(json.loads,gzip.open(W/'colibri-c4-pool/selecionadas.jsonl.gz')):
        if r['stratum']=='retention':
            groups[r['source']].append(emit('retencao',r['source'],r['language'],r['group'],r['state'],r['questions']['q'],r['expected']['q']))
    for k,n in {'mintaka':768,'clinc150_oos':384,'winogrande_xl':384,'bank':256,'mtop':256,'ruletaker':384,'when':448,'quartz':192}.items():take(pickrows(groups[k]),n,train,reserved)
    assert len(train)==16384
    rng.shuffle(train)
    tok=Tokenizer.from_file(str(W/'colibri-public-rebuild/seven-run/tokenizer/tokenizer.json'))
    packed=[]
    for r in train:
        _,item=next(encode_request(dict(state=r['state'],questions={'q':r['q']},run_id=r['id']),tok,clef))
        if item is None:raise ValueError('context '+r['id'])
        q=item.questions[0];keys=q.option_ids
        packed.append(dict(id=r['id'],reference_tokens=len(item.input_ids),input_ids=list(item.input_ids),question_span=q.question_span,option_spans=q.option_spans,option_ids=keys,gold_option=keys.index(r['gold']),question_type=q.question_type))
    dest=D/'pool.parquet';pq.write_table(pa.Table.from_pylist(packed),dest,row_group_size=256,compression='zstd')
    (D/'dev.json').write_text(dump(dev))
    with gzip.open(D/'sources.jsonl.gz','wt') as f:
        for r in train:f.write(dump(r)+'\n')
    order=sha(''.join(r['id']+'\n' for r in train).encode())
    total=sum(len(r['input_ids']) for r in packed)
    meta=json.loads((W/'colibri-c4-oficiais/R07/R07.json').read_bytes())
    pool=sha(''.join(dump(r)+'\n' for r in train).encode())
    for arm,parent in [('C2','colibri-c2-pool/R07-C2'),('C4','colibri-c4-resultados/R07-C4')]:
        folder=ROOT/'outputs'/parent/'final'
        write(D/(arm+'.json'),dict(meta,parent='R07-'+arm,label='R07-C5-'+arm,rows=len(train),native_input_tokens=total,reference_tokens=total,ordered_ids_sha256=order,pool_sha256=pool,encoded_file_sha256=fh(dest),parent_files={k:fh(folder/k) for k in meta['parent_files']}))
    write(OUT/'protocolo.json',dict(pool_sha256=pool,parquet_sha256=fh(dest),tokenizer_sha256=fh(W/'colibri-public-rebuild/seven-run/tokenizer/tokenizer.json'),ordered_ids_sha256=order,rows=len(train),native_tokens=total,reference_unit='equal to native in C5',pilot_rows=3072,pilot_steps=48,full_steps=256,prefix_sha256=sha(''.join(r['id']+'\n' for r in train[:3072]).encode()),sources=collections.Counter(r['source'] for r in train),families=collections.Counter(r['family'] for r in train),types=collections.Counter(r['q']['type'] for r in train),languages=collections.Counter(r['lang'] for r in train),dev_sha256=fh(D/'dev.json'),dev=collections.Counter(r['family'] for r in dev),selection='Unweighted mean of exact accuracy across five dev families; ties: higher retention then C4. Native single forward. Final 15 withheld.',max_usd=5,licenses={'MASSIVE':'Amazon MASSIVE, CC BY 4.0, EN train, utterance reformatted; dev separately','GoEmotions':'Demszky et al., Apache-2.0, simplified English annotations, train/validation separate','replay':'subset of existing authorized C4 retention inventory','autoral':'new Colibri templates in EN and pt-BR'}))
    print(total,len(dev),flush=True)
if __name__=='__main__':main()
