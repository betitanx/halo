"""Counterfactual decisions. Structured facts determine labels before any text is tokenized."""
import hashlib
import itertools
import json
import operator
import random
from pathlib import Path

from natural import natural_rows

HERE=Path(__file__).resolve().parent
OUT=HERE.parent.parent/'outputs'
LANGS=('en','pt-BR')

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()

def make(stratum,domain,scene,variant,lang,state,instruction,options,gold,meta):
    group=f'{stratum}/{domain}/{scene}'
    uid=digest(f'colibri-c4-v1/{group}/{variant}/{lang}')
    indexes=list(range(len(options)))
    random.Random(uid).shuffle(indexes)
    menu={f'opt{slot}':options[j] for slot,j in enumerate(indexes)}
    return dict(id=uid,group=group,language=lang,state=state,questions={'q':dict(type='choice',instructions=instruction,criteria=menu)},
                expected={'q':f'opt{indexes.index(gold)}'},source='C4/'+domain,stratum=stratum,variant=str(variant),provenance=meta)

OPS={
    'ge':(operator.ge, ('at least','no fewer than','a minimum of'),('pelo menos','no mínimo','uma quantidade igual ou superior a')),
    'gt':(operator.gt, ('more than','strictly above','a figure exceeding'),('mais de','uma quantidade superior a','um número estritamente acima de')),
    'le':(operator.le, ('at most','no more than','a maximum of'),('no máximo','uma quantidade igual ou inferior a','até')),
    'lt':(operator.lt, ('less than','strictly below','a figure under'),('menos de','um número estritamente abaixo de','uma quantidade inferior a'))}

# Read real populations as historical entries. Only the fictional publication rule changes.
def thresholds():
    src=HERE.parent/'colibri-evidencia-limites/fontes/cidades.geojson'
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='fd3fa867a320cbd5c5b6bb5bc550afeec2939fb2cef688e508007282a55ac42f'
    old_regions={'BR','US','CA','AU','NZ','IE','GB','PT'}
    places=[r['properties'] for r in json.loads(src.read_bytes())['features']]
    places=[r for r in places if r['iso_a2'] not in old_regions and r['name'] and isinstance(r['pop_max'],int) and r['pop_max']>500]
    places.sort(key=lambda r:digest('c4/city/'+str(r['ne_id'])))
    for i,city in enumerate(places[:1024]):
        rng=random.Random('c4/atlas/'+str(i));v=city['pop_max']; op=list(OPS)[i%4];func,*terms=OPS[op]
        flag=('none','none','include','exclude')[i//4%4]
        for variant,offset in enumerate([-1,0,1,rng.randint(2,9)*rng.choice([-1,1])]):
            threshold=v+offset
            # Three tests at the boundary. The fourth is an overriding decision or a missing field.
            ex=flag if variant==3 else 'none'
            visible=variant!=3 or i%8 in (2,3,6,7)
            valid=func(v,threshold) if visible else None
            gold=0 if ex=='include' else 1 if ex=='exclude' else (2 if valid is None else int(not valid))
            for l,lang in enumerate(LANGS):
                rule=terms[l][(i+variant)%3]
                quantity=str(v) if visible else ('unrecorded','sem registro')[l]
                special=({'none':'No exception applies.','include':'The editor approved an exception: include this entry regardless of population.','exclude':'The editor withdrew this entry irrespective of its population.'},
                         {'none':'Não há exceção aplicável.','include':'A edição autorizou uma exceção: incluir esta entrada independentemente da população.','exclude':'A edição retirou esta entrada, independentemente da população.'})[l][ex]
                nm=f"{city['name']} ({city['iso_a2']})"
                obs=(f'The archived population entry for {nm} reads: {quantity}.', f'A ficha populacional arquivada de {nm} traz o valor: {quantity}.')[l]
                pol=(f'For this fictional edition, a place qualifies with {rule} {threshold} residents.',f'Nesta edição fictícia, entra a localidade que tiver {rule} {threshold} habitantes.')[l]
                clauses=[obs,pol,special];random.Random(f'doc/{i}/{variant}').shuffle(clauses)
                yield make('limits','atlas',i,variant,lang,' '.join(clauses),
                           ('What should the editor do with this entry?','Que decisão cabe à edição para esta entrada?')[l],
                           (('Include','Leave out','Request the missing population'),('Incluir','Deixar de fora','Solicitar a população ausente'))[l],gold,
                           dict(ne_id=city['ne_id'],value=v if visible else None,op=op,threshold=threshold,exception=ex,source_field='pop_max'))

# Each pair is a pair of records from a different operational setting. Fields and outcomes map by meaning.
DOMAINS=[
    ('bookmobile','biblioteca itinerante','route confirmed','rota confirmada','return crates ready','caixas de devolução prontas','send the bookmobile','enviar a biblioteca móvel'),
    ('tool library','oficina de empréstimos','reservation confirmed','reserva confirmada','kit checked','kit conferido','hand over the kit','entregar o kit'),
    ('dance festival','festival de dança','slot confirmed','horário confirmado','floor inspected','piso inspecionado','open the rehearsal','abrir o ensaio'),
    ('photo lab','laboratório fotográfico','print approved','impressão aprovada','paper stocked','papel disponível','start printing','iniciar a impressão'),
    ('parcel depot','central de encomendas','recipient confirmed','destinatário confirmado','label checked','etiqueta conferida','dispatch the parcel','despachar a encomenda'),
    ('audio archive','acervo sonoro','release signed','autorização assinada','master checked','matriz conferida','release the recording','liberar a gravação'),
    ('community garden','horta comunitária','plot assigned','canteiro atribuído','water available','água disponível','open the plot','liberar o canteiro'),
    ('repair workshop','oficina de reparos','estimate approved','orçamento aprovado','part delivered','peça entregue','start the repair','iniciar o reparo'),
]
NAMES='Lia Iara Bento Ubiraci Inês Teo Mara Yara Nara Celso Samira Luís Rosa Elisa Joana Rui Valter Eva Alice Gil Alan Sílvia'.split()
TAGS='Ipê Cedro Rubi Ônix Lótus Lua Coral Anil Brisa Jade Ágata Duna Sol Nuvem Lira Íris Maré Caju Lago Pinho Cobre Topázio'.split()
MODES=('and','or','only_first','unless')
def action_truth(mode,x,y):
    return {'and':x and y,'or':x or y,'only_first':x,'unless':x and not y}[mode]

def evidence():
    for i in range(1440):
        rng=random.Random('c4/evid/'+str(i));ctx=DOMAINS[i%len(DOMAINS)]
        who,other=rng.sample(NAMES,2);site,other_site=rng.sample(TAGS,2)
        mode=MODES[i//len(DOMAINS)%len(MODES)]
        # Find an assignment for which switching the first condition switches the actual decision.
        y={'and':True,'or':False,'only_first':rng.choice((False,True)),'unless':False}[mode]
        default_x=rng.choice((False,True)); background=rng.choice((False,True))
        for v in range(4):
            x=default_x if v in (0,1) else (not default_x if v==2 else None)
            # Sometimes omit only the irrelevant second field. The first field can still settle the question.
            yy=y
            if v==3 and i%4==0:
                x=True if mode=='or' else False if mode in ('and','unless') else default_x
                yy=None
            poss={action_truth(mode,xx,bb) for xx in ((False,True) if x is None else (x,)) for bb in ((False,True) if yy is None else (yy,))}
            gold=int(not next(iter(poss))) if len(poss)==1 else 2
            for l,lang in enumerate(LANGS):
                domain,fa,fb,act=ctx[l],ctx[2+l],ctx[4+l],ctx[6+l]
                labels=[fa,fb]; vals=[x,yy]
                styles=(i+(v==1))%3
                def stmt(flag,val):
                    if not l:
                        if val is None:return [f'The team left “{flag}” blank.',f'Whether “{flag}” holds is still unknown.',f'{flag}: no entry.'][styles]
                        if val:return [f'The handover verifies “{flag}”.',f'“{flag}” was confirmed at handover.',f'{flag}: yes.'][styles]
                        return [f'The handover explicitly rules out “{flag}”.',f'The team marked “{flag}” as false.',f'{flag}: no.'][styles]
                    if val is None:return [f'A equipe deixou “{flag}” em branco.',f'Ainda falta saber se vale “{flag}”.',f'{flag}: sem informação.'][styles]
                    if val:return [f'A passagem de turno confirma “{flag}”.',f'A equipe deu como certo “{flag}”.',f'{flag}: sim.'][styles]
                    return [f'A passagem de turno descarta expressamente “{flag}”.',f'A equipe marcou “{flag}” como falso.',f'{flag}: não.'][styles]
                rules=({'and':f'Both “{fa}” and “{fb}” are required.','or':f'Either “{fa}” or “{fb}” suffices.','only_first':f'Use “{fa}” alone; “{fb}” is just for the archive.','unless':f'Proceed when “{fa}” holds, unless “{fb}” also holds.'},
                       {'and':f'É preciso confirmar tanto “{fa}” quanto “{fb}”.','or':f'Basta confirmar “{fa}” ou “{fb}”.','only_first':f'Vale apenas “{fa}”. O item “{fb}” serve para arquivo.','unless':f'Prossiga quando houver “{fa}”, salvo se “{fb}” também ocorrer.'})[l]
                facts=[stmt(n,vv) for n,vv in zip(labels,vals)]
                if (i+v)%2:facts.reverse()
                target=(f'{who}, {site}: ',f'{who}, {site}: ')[l]+' '.join(facts)
                distract=f'{other}, {other_site}: '+stmt(fa,background)
                blocks=[target,distract];random.Random(f'shuffle/{i}/{v}').shuffle(blocks)
                state='\n'.join([domain+'. '+rules[mode],*blocks])
                inst=(f'Under the stated rule, should {who} proceed to {act} for {site}?',f'Pela regra informada, {who} pode {act} em {site}?')[l]
                opts=(('Proceed','Hold because the rule fails','Ask for the deciding fact'),('Prosseguir','Reter por descumprimento da regra','Solicitar o dado decisivo'))[l]
                yield make('evidence','operations',i,v,lang,state,inst,opts,gold,dict(mode=mode,x=x,y=yy,setting=ctx[0]))

# Naturalistic, authored opinion sentences. The labels distinguish topic, polarity, and subject.
ASPECTS=[
('lighting','iluminação',('I could read the smallest print.','Even the main sign disappeared in shadow.'),('Deu para ler até as letras miúdas.','Até a placa principal sumiu na sombra.')),
('waiting time','tempo de espera',('We walked straight in.','The queue barely moved all afternoon.'),('A gente entrou de primeira.','A fila mal andou a tarde inteira.')),
('directions','orientação',('We found our stop without asking anyone.','We took three wrong turns following the arrows.'),('Achamos a parada sem perguntar a ninguém.','Erramos o caminho três vezes seguindo as setas.')),
('seating','assentos',('My back felt fine even after hours in the chair.','I stood up because the chair hurt my back.'),('Mesmo depois de horas na cadeira, minhas costas estavam bem.','Tive de levantar porque a cadeira machucava as costas.')),
('staff assistance','atendimento',('The attendant stayed until everything was sorted.','The attendant walked away without answering.'),('A atendente ficou até resolver tudo.','A atendente saiu sem responder.')),
('sound','som',('Every word reached the back row clearly.','The words dissolved into an echo.'),('Cada palavra chegou nítida à última fila.','As palavras se perderam no eco.')),
('price','preço',('The ticket fit our small allowance.','We gave up after seeing the ticket price.'),('O ingresso coube no nosso orçamento apertado.','Desistimos quando vimos o preço do ingresso.')),
('cleanliness','limpeza',('The floors were spotless on arrival.','We found yesterday’s rubbish still on the floor.'),('O piso estava impecável quando chegamos.','O lixo de ontem ainda estava espalhado pelo chão.'))]
VENUES=[('venue','espaço'),('museum','museu'),('fair','centro de feiras'),('gallery','centro de exposições'),('theatre','teatro'),('visitor centre','centro de visitantes')]

def aspects():
    for i in range(384):
        rng=random.Random(f'c4/opinions/{i}');a,b=rng.sample(TAGS,2);kind=VENUES[i%len(VENUES)]
        topics=rng.sample(range(len(ASPECTS)),4);signs=[rng.randrange(2) for _ in topics]
        # Always ask about one documented and one undocumented aspect for each site.
        absent=rng.sample([k for k in range(8) if k not in topics],2)
        for l,lang in enumerate(LANGS):
            clauses=[]
            for j,location in enumerate((a,b)):
                items=[ASPECTS[topics[k]][2+l][signs[k]] for k in (2*j,2*j+1)]
                clauses.append((f'At the {location} {kind[l]}: ' if not l else f'No {kind[l]} {location}: ')+' '.join(items))
            if i%2:clauses.reverse()
            state='\n'.join(clauses)
            for j,place in enumerate((a,b)):
                # Test both polarities about a documented aspect, then both about an absent or other-site aspect.
                probe=topics[j*2+(i%2)]
                negative_topic=absent[j] if i%2 else topics[(1-j)*2+(i%2)]
                for k,(aspect,polarity) in enumerate(itertools.product((probe,negative_topic),(0,1))):
                    pos=('favourably','unfavourably')[polarity] if not l else ('favoravelmente','desfavoravelmente')[polarity]
                    topic=ASPECTS[aspect][l]
                    inst=(f'Does the reviewer assess {topic} {pos} at {place}?',f'A avaliação descreve {topic} {pos} em {place}?')[l]
                    gold=0 if aspect==probe and polarity==signs[topics.index(probe)] else 1
                    opts=(('Yes, supported','No supporting statement'),('Sim, há apoio no texto','O texto não sustenta isso'))[l]
                    yield make('aspects','visits',i,4*j+k,lang,state,inst,opts,gold,dict(site=j,topic=aspect,polarity=polarity,sites=[a,b],topics=topics,signs=signs))

def order():
    seen_rosters=set()
    for i in range(512):
        rng=random.Random(f'c4/order/{i}');size=(3,4,5,6)[i%4]
        members=rng.sample(NAMES,size)
        while tuple(sorted(members)) in seen_rosters:
            members=rng.sample(NAMES,size)
        seen_rosters.add(tuple(sorted(members)))
        rank=rng.randrange(size)
        slots=sorted(members);changed=list(members)
        other=rank+1 if rank<size-1 else rank-1
        changed[rank],changed[other]=changed[other],changed[rank]
        edge_order=rng.sample(range(size-1),size-1)
        for v in range(4):
            seq=members if v<2 else changed
            for l,lang in enumerate(LANGS):
                facts=[]
                for k in edge_order:
                    a,b=seq[k:k+2]
                    if v%2==0:
                        opts=((f'{a} checked in earlier than {b}.',f'{b} checked in later than {a}.'),
                              (f'{a} fez o registro antes de {b}.',f'{b} fez o registro depois de {a}.'))[l]
                    else:
                        opts=((f'By the time {b} signed in, {a} had already signed.',f'{a} was already on the list when {b} signed.'),
                              (f'Quando {b} assinou, a assinatura de {a} já constava na lista.',f'{a} já tinha assinado a lista quando chegou a vez de {b}.'))[l]
                    facts.append(opts[(i+k)%2])
                state=('Only these people signed: ' if not l else 'Só estas pessoas assinaram: ')+', '.join(slots)+'. '+' '.join(facts)
                inst=(f'Whose signature was number {rank+1}?',f'De quem é a assinatura na posição {rank+1}?')[l]
                yield make('order','signatures',i,v,lang,state,inst,slots,slots.index(seq[rank]),
                           dict(sequence=seq,rank=rank,style=v%2))

def make_all():
    return [*thresholds(),*evidence(),*aspects(),*order(),*natural_rows('openrefine',make)]
