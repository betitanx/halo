"""Create bilingual, fictional case files with executable three-way decisions."""
from datetime import date, timedelta
from hashlib import sha256
from itertools import product
import random

COUNTS = {"limites": 3000, "precedencia": 2000, "evidencia": 1000}
# Each group has its own sampled parameters and four related decisions, in one language.
DESKS = [
    ("cadernos","notebooks","papelaria","stationery shop"),("latas","tins","feira","market"),
    ("painéis","panels","galeria","gallery"),("vasos","pots","viveiro","nursery"),
    ("cadeiras","chairs","auditório","auditorium"),("mapas","maps","posto turístico","tourism desk"),
    ("capas","covers","encadernadora","bindery"),("potes","jars","cozinha comunitária","community kitchen"),
    ("rolos","rolls","loja de tecidos","fabric shop"),("canecas","mugs","cooperativa","cooperative"),
    ("convites","invitations","sala de eventos","event venue"),("bolsas","bags","atelier","design studio"),
    ("livretos","booklets","editora","publisher"),("toalhas","towels","lavanderia","laundry"),
    ("etiquetas","labels","gráfica","print shop"),("cestas","baskets","armazém","storehouse"),
    ("molduras","frames","exposição","exhibition"),("envelopes","envelopes","papelaria postal","mailing desk"),
    ("cabides","hangers","guarda-volumes","cloakroom"),("cartazes","posters","teatro","theatre"),
]
ACTIONS = [
    (("confirmar a reserva","confirm the reservation"),("recusar a reserva","decline the reservation")),
    (("autorizar a separação","authorize picking"),("impedir a separação","stop picking")),
    (("aceitar o pedido","accept the request"),("devolver o pedido","return the request")),
    (("emitir o comprovante","issue the receipt"),("reter o comprovante","withhold the receipt")),
]
FLAGS=[("assinatura conferida","signature checked"),("cadastro ativo","active registration"),("vistoria concluída","inspection complete"),("origem confirmada","origin confirmed"),("acesso validado","access validated"),("endereço verificado","address verified")]
MARKS=[("prioridade local","local priority"),("selo especial","special stamp"),("exceção registrada","recorded exception"),("revisão especial","special review")]
KINDS=["min","max","over","under","band","outside","sum","net","pack","deadline","start","period"]
WORDS=[("zero","zero"),("um","one"),("dois","two"),("três","three"),("quatro","four"),("cinco","five"),("seis","six"),("sete","seven"),("oito","eight"),("nove","nine"),("dez","ten"),("onze","eleven"),("doze","twelve"),("treze","thirteen"),("catorze","fourteen"),("quinze","fifteen"),("dezesseis","sixteen"),("dezessete","seventeen"),("dezoito","eighteen"),("dezenove","nineteen"),("vinte","twenty")]
def digest(s): return sha256(s.encode()).hexdigest()

def relation(k,x,t,h):
    if k in ("min","sum","net","pack","start"):return x>=t
    if k=="over":return x>t
    if k in ("max","deadline"):return x<=t
    if k=="under":return x<t
    if k in ("band","period"):return t<=x<=h
    if k=="outside":return x<t or x>h
    raise ValueError(k)

def verdict(bits,mode):
    """Return an action only if every completion of the missing facts agrees."""
    outcomes=set()
    for measured,flag,mark in product(*[(False,True) if bit is None else (bit,) for bit in bits]):
        if mode=="both":passed=measured and flag
        elif mode=="either":passed=measured or flag
        elif mode=="unmarked":passed=measured and not mark
        elif mode=="priority":passed=mark or (measured and flag)
        elif mode=="veto":passed=not mark and (measured or flag)
        elif mode=="waiver":passed=flag and (mark or measured)
        elif mode=="alternative":passed=measured if not mark else flag
        else:raise ValueError(mode)
        outcomes.add("pass" if passed else "fail")
    return next(iter(outcomes)) if len(outcomes)==1 else "ask"

def axis_text(k,t,h,x,u,r,l,style):
    def L(pt,en):return (pt,en)[l]
    def n(v):return WORDS[v][l] if style and 0<=v<len(WORDS) else str(v)
    d0=date(2027,1,1)+timedelta(days=style*87)
    def day(v):
        d=d0+timedelta(days=v)
        return d.strftime("%d/%m/%Y") if l==0 else d.isoformat()
    if k in ("deadline","start","period"):
        cues={"deadline":L("a data deve ser até "+day(t)+", inclusive","the date must be on or before "+day(t)), "start":L("a data deve ser a partir de "+day(t)+", inclusive","the date must be on or after "+day(t)), "period":L("a data deve cair de "+day(t)+" a "+day(h)+", inclusive","the date must fall between "+day(t)+" and "+day(h)+", including both dates")}
        return cues[k],L("Data do atendimento","Service date"),day(x)
    val=n(x)
    if k=="sum":
        cue=L(f"a soma das duas entregas deve atingir {n(t)} {u}",f"both deliveries together must total at least {n(t)} {u}")
        val=L(f"{n(x-r)} na primeira e {n(r)} na segunda",f"{n(x-r)} in the first and {n(r)} in the second")
    elif k=="net":
        cue=L(f"após descontar as devoluções, devem restar pelo menos {n(t)} {u}",f"at least {n(t)} {u} must remain after returns")
        val=L(f"{n(x+r)} recebidos, {n(r)} devolvidos",f"{n(x+r)} received, {n(r)} returned")
    elif k=="pack":
        cue=L(f"cada caixa contém {r} {u} e o total deve chegar a {n(t)} {u}",f"each box holds {r} {u} and the total must reach {n(t)} {u}")
        val=L(f"{x//r} caixas fechadas e {x%r} unidades avulsas",f"{x//r} full boxes and {x%r} loose units")
    else:
        cues={"min":L(f"pelo menos {n(t)}",f"at least {n(t)}"),"max":L(f"no máximo {n(t)}",f"at most {n(t)}"),"over":L(f"mais de {n(t)}",f"more than {n(t)}"),"under":L(f"menos de {n(t)}",f"fewer than {n(t)}"),"band":L(f"de {n(t)} a {n(h)}, inclusive",f"between {n(t)} and {n(h)}, inclusive"),"outside":L(f"abaixo de {n(t)} ou acima de {n(h)}",f"below {n(t)} or above {n(h)}")}
        cue=L("a quantidade deve ser ","the quantity must be ")+cues[k]+" "+u
    return cue,L("Contagem","Count"),val

def make_group(category,i):
    group=digest(f"colibri-rules-c3-v1/{category}/{i}")
    rng=random.Random(int(group[:16],16)); l=i%2; lang=("pt-BR","en")[l]
    def L(pt,en):return (pt,en)[l]
    desk=rng.choice(DESKS); unit,site=desk[l],desk[2+l]
    flag=rng.choice(FLAGS)[l]; mark=rng.choice(MARKS)[l]
    actions=rng.choice(ACTIONS); p,f=[v[l] for v in actions]
    if rng.choice([True,False]):p,f=f,p
    ask=rng.choice([L("pedir o dado que falta","ask for the missing detail"),L("solicitar esclarecimento","request clarification"),L("consultar o responsável antes de decidir","check with the record owner before deciding")])
    mode=rng.choice({"limites":["both","either","unmarked"],"precedencia":["priority","veto","waiver","alternative"],"evidencia":["both","either","unmarked","priority","veto","waiver","alternative"]}[category])
    axis=0 if category=="limites" else (2 if category=="precedencia" else rng.choice([0,1,2]))
    t=rng.choice([rng.randint(8,20),rng.randint(21,95),rng.randint(96,360)]); h=t+rng.randint(2,13)
    kind=rng.choice(KINDS); rem=rng.randint(2,4); style=rng.randrange(3)
    candidates=sorted({t-2,t-1,t,t+1,t+2,h-1,h,h+1,h+2})
    false_x=rng.choice([x for x in candidates if not relation(kind,x,t,h)])
    true_x=rng.choice([x for x in candidates if relation(kind,x,t,h)])
    # Keep any non-decisive uncertainty: a missing fact alone is not a reason to abstain.
    pivots=[]
    for bits in product((False,True,None),repeat=3):
        if bits[axis] is not None:continue
        if verdict(bits,mode)!="ask":continue
        pair=[]
        for b in (False,True):
            q=list(bits);q[axis]=b;pair.append(verdict(q,mode))
        if set(pair)=={"pass","fail"}:pivots.append(bits)
    if not pivots:
        # E.g. a mark is not used by an AND of measured condition and confirmation.
        axis=0
        for b1,b2 in product((False,True,None),repeat=2):
            bits=(None,b1,b2)
            if {verdict((x,b1,b2),mode) for x in (False,True)}=={"pass","fail"}:pivots.append(bits)
    base=list(rng.choice(pivots))
    amount=rng.randint(1,150);other=rng.choice([4,11,17]);origin=rng.choice(["Orla","Aurora","Delta","Rio Claro","Serra","Pomar"])
    method={
       "both":L(f"Exija o critério e a confirmação de «{flag}».",f"Both the criterion and confirmation of “{flag}” are required."),
       "either":L(f"Basta atender ao critério ou ter «{flag}» confirmado.",f"Either meeting the criterion or having “{flag}” confirmed is sufficient."),
       "unmarked":L(f"Exija o critério. A marca «{mark}» impede o enquadramento mesmo se o critério for atendido.",f"Require the criterion. The “{mark}” mark disqualifies the case even when it meets the criterion."),
       "priority":L(f"Normalmente exija o critério e «{flag}». Se houver a marca «{mark}», considere o caso enquadrado independentemente dos demais itens.",f"Normally require both the criterion and “{flag}”. The “{mark}” mark qualifies the case regardless of the other items."),
       "veto":L(f"O critério ou «{flag}» bastam. A presença de «{mark}» anula ambas as vias.",f"Either the criterion or “{flag}” is sufficient. The presence of “{mark}” cancels both paths."),
       "waiver":L(f"«{flag}» é indispensável em todos os casos. Com essa confirmação, exija também o critério, salvo quando existir «{mark}».",f"“{flag}” is always mandatory. With that confirmation the criterion is also required, unless “{mark}” is present."),
       "alternative":L(f"Sem «{mark}», use apenas o critério. Com essa marca, substitua o critério por «{flag}».",f"Without “{mark}”, use only the criterion. With this mark, replace the criterion with “{flag}”.")
    }[mode]
    qtext=rng.choice([L("Qual encaminhamento está justificado agora?","Which next step is justified now?"),L("Escolha a ação cabível para a ficha atual.","Choose the appropriate action for the current record."),L("Que decisão decorre do regulamento local?","What decision follows from the local rules?")])
    keys=["a","b","c"];rng.shuffle(keys);mapping=dict(zip(("pass","fail","ask"),keys));criteria=dict(zip(keys,(p,f,ask)))
    layouts=list(range(4));rng.shuffle(layouts)
    nuisance=("Registro de outro turno","Separate shift log")[l]
    # The fourth record repeats an outcome with a different, explicitly irrelevant ledger value.
    repeat_outcome=("pass","fail","ask")[(i//2)%3]
    first_three=[]
    for pivot in (False,True,None):
        cur=base.copy();cur[axis]=pivot;first_three.append(cur)
    repeated=next(bits for bits in first_three if verdict(bits,mode)==repeat_outcome)
    for v,bits in enumerate(first_three+[repeated]):
        x=true_x if bits[0] else false_x
        cue,name,measurement=axis_text(kind,t,h,x,unit,rem,l,style)
        unknown=L("sem registro","not recorded")
        def status(b):return unknown if b is None else (L("sim","yes") if b else L("não","no"))
        facts=[f"{name}: {measurement if bits[0] is not None else unknown}",f"{flag}: {status(bits[1])}",f"{mark}: {status(bits[2])}",f"{nuisance} ({origin}): {amount+(other if v==3 else 0)} {unit}"]
        facts="; ".join(facts[j] for j in layouts)+"."
        source=L(f"Ficha de atendimento — {site}.",f"Service record — {site}.")
        rule=L("Critério da unidade: ","Local criterion: ")+cue+". "+method
        action=L(f"Se houver enquadramento, a ação é «{p}»; se não houver, «{f}». Só peça esclarecimento se o dado ausente puder mudar essa escolha.",f"For a qualifying case use “{p}”; for a nonqualifying case use “{f}”. Ask for clarification only if the missing information could change that choice.")
        state=[source+" "+rule+" "+action+"\n"+facts,source+"\n"+facts+"\n"+rule+" "+action,source+"\n"+action+" "+rule+"\n"+facts][style]
        answer=verdict(bits,mode)
        yield dict(id=digest(group+"/"+str(v)),group=group,language=lang,source="colibri_authored",stratum=category,state=state,
             questions={"q":{"type":"choice","instructions":qtext,"criteria":criteria}},expected={"q":mapping[answer]},
             provenance=dict(kind=kind,mode=mode,threshold=t,upper=h,pivot=axis,facts=bits,active_quantity=x if bits[0] is not None else None,
                             meaning=answer,variant=v,labels=mapping,site=site))
