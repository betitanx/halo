"""Build matched evidence curricula. No external data, network or model calls."""
import copy
import gzip
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/colibri-r07-ab-evidencia'
DOCS = tuple("ABCD")
KINDS = ("priority", "validity", "withdrawal", "original", "tie", "absence")
DOMAINS = {
    "train": [("receiving depot","recebimento de cargas"),("irrigation board","distribuição de água"),
              ("costume inventory","acervo de figurinos"),("library transfer","transferência de acervo"),
              ("workshop intake","entrada na oficina"),("seed distribution","distribuição de sementes")],
    "dev": [("archive loan","empréstimo do arquivo"),("lighting inspection","revisão da iluminação")],
    "test": [("orchard maintenance","manutenção do pomar"),("map restoration","restauração de mapas")],
}
CONTROL = {"en":"signed field inspection","pt-BR":"inspeção presencial"}
PILOT_WORLDS = 384

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def draw(kind, rng):
    a,b,c,d = rng.sample(DOCS,4)
    cut = rng.randint(9,24)
    floor,low,mid,high,ceiling = sorted(rng.sample(range(1,25),5))
    ranks = {a:high,b:mid,c:low,d:rng.choice([floor,ceiling])}
    table = {}
    for code in DOCS:
        table[code] = dict(rank=ranks[code], day=cut+rng.randint(0,6),
                           live=True, original=True)
    if ranks[d]==ceiling or kind=="absence" or rng.random()<.5:
        decoy = rng.choice(["live","day","original"])
        if decoy == "day":table[d]["day"]=cut-rng.randint(1,6)
        else:table[d][decoy]=False
    earliest = rng.choice([True,False])
    original = dict(table=table,cut=cut,earliest=earliest)
    variant = copy.deepcopy(original)
    v = variant["table"]
    if kind=="priority":
        v[a]["rank"],v[b]["rank"]=v[b]["rank"],v[a]["rank"]
    elif kind=="validity":
        table[c]["day"]=cut-rng.randint(1,6)
        v[a]["day"],v[c]["day"]=table[c]["day"],table[a]["day"]
    elif kind=="withdrawal":
        table[c]["live"]=False
        v[a]["live"]=False
    elif kind=="original":
        table[c]["original"]=False
        v[a]["original"]=False
    elif kind=="tie":
        table[b]["rank"]=high
        v[b]["rank"]=high
        variant["earliest"]=not earliest
    elif kind=="absence":
        # All configurations retain some recent, active and original records.
        # Only the intersection of those properties separates absence from presence.
        table[b]["live"]=False
        table[c]["day"]=cut-rng.randint(1,6)
        v[b]["live"]=False
        v[a]["day"],v[c]["day"]=table[c]["day"],table[a]["day"]
        table[c]["live"]=False
        v[c]["live"]=False
    return original,variant

def solve(world):
    ok=[(rec['rank'],key) for key,rec in world['table'].items()
        if rec['live'] and rec['original'] and rec['day']>=world['cut']]
    if not ok: return 'none'
    best=max(score for score,_ in ok)
    winners=sorted(key for score,key in ok if score==best)
    return winners[0] if world['earliest'] else winners[-1]

def semantic_key(world):
    cut=world['cut']
    fields=[(k,r['rank'],r['day']-cut,r['live'],r['original'])
            for k,r in sorted(world['table'].items())]
    return digest(json.dumps([world['earliest'],fields]))

def render(w, domain, lang, layout, order, batch, stamp):
    pt=lang=='pt-BR'
    area=domain[pt]
    day=str(w['cut'])
    tie=('menor' if w['earliest'] else 'maior') if pt else ('first' if w['earliest'] else 'last')
    previous=('maior' if tie=='menor' else 'menor') if pt else ('last' if tie=='first' else 'first')
    header=(f"Setor: {area}. Dia mínimo: {day}. Desempate por letra: {tie}. Regra arquivada: {previous}."
            if pt else f"Desk: {area}. Earliest day: {day}. Alphabetical tie-break: {tie}. Archived rule: {previous}.")
    prompt=("Escolha o documento original, vigente e dentro do prazo com a maior prioridade. "
            "Use o desempate indicado se necessário. Marque ausência se nenhum servir. Ignore o carimbo de arquivo e o lote."
            if pt else "Choose the highest-priority original record that is active and meets the date limit. "
            "Apply the stated tie-break if needed. Select none if no record qualifies. Ignore the filing stamp and the batch.")
    if layout in ('cards','notes'):
        prompt=("Qual registro atende aos três requisitos (origem própria, vigência e dia mínimo) e lidera em prioridade? "
                "Siga o desempate informado. Se a lista válida estiver vazia, indique ausência. Lote e carimbo são administrativos."
                if pt else "Which entry meets all three requirements (original source, active status and minimum day) and leads on priority? "
                "Follow the specified tie-break. If no valid entry remains, report none. Batch and stamp are administrative.")
    lines=[header]
    for k in order:
        r=w['table'][k]
        status=(("vigente" if r['live'] else "retirado") if pt else ("active" if r['live'] else "withdrawn"))
        src=(("original" if r['original'] else "cópia") if pt else ("original" if r['original'] else "copy"))
        priority=r['rank']; date=r['day']
        if layout=='ledger':
            body=(f"dia={date} | origem={src} | prioridade={priority} | situação={status}" if pt
                  else f"day={date} | source={src} | priority={priority} | status={status}")
        elif layout=='notes':
            body=(f"{status}, prioridade {priority}. Registro {src} do dia {date}." if pt
                  else f"{status}, priority {priority}. A {src} record from day {date}.")
        elif layout=='cards':
            body=(f"origem {src}; dia {date}; {status}; prioridade {priority}" if pt
                  else f"source {src}; day {date}; {status}; priority {priority}")
        else:
            body=(f"prioridade {priority} / dia {date} / {src} / {status}" if pt
                  else f"priority {priority} / day {date} / {src} / {status}")
        mark=CONTROL[lang] if k==stamp else ('rotina' if pt else 'routine')
        lines.append(f"{k} — {body} | {mark}")
    lines.append(("Lote " if pt else "Batch ")+str(batch)+".")
    q=dict(type="choice",instructions=prompt,criteria={**{k:k for k in DOCS},"none":"Nenhum" if pt else "None"})
    return "\n".join(lines), q

def build():
    OUT.mkdir(exist_ok=True,parents=True)
    seen=set()
    for split,num in [('train',1536),('dev',48),('test',48)]:
        rng=random.Random(f"colibri.evidence.paired.v2.{split}.40833")
        arm_rows={'A':[], 'B':[]}
        # Deconfounded stamps stay fixed across each bilingual group of counterfactuals.
        stamps=[]
        for start in range(0,num,48):
            block=list(DOCS)*11+[None]*4
            rng.shuffle(block)
            stamps+=block
        for i in range(num):
            kind=KINDS[i%len(KINDS)]
            if i%48==0:
                target={}
                for op in KINDS:
                    targets=[]
                    for _ in range(2):
                        codes=rng.sample(DOCS,4)
                        shift=rng.randint(1,3)
                        targets.extend((code,'none' if op=='absence' else codes[(j+shift)%4]) for j,code in enumerate(codes))
                    rng.shuffle(targets)
                    target[op]=targets
            wanted=target[kind][(i%48)//len(KINDS)]
            while True:
                worlds=draw(kind,rng)
                hashes=[semantic_key(w) for w in worlds]
                if tuple(map(solve,worlds))==wanted and len(set(hashes))==2 and seen.isdisjoint(hashes):break
            seen.update(hashes)
            golds=[solve(w) for w in worlds]
            assert golds[0]!=golds[1] and ((kind=='absence')==('none' in golds))
            order=rng.sample(DOCS,4)
            domain=rng.choice(DOMAINS[split])
            layout=rng.choice(['ledger','notes']) if split=='train' else ('cards' if split=='dev' else 'slips')
            batch=rng.sample(range(100,999),2)
            harmless_doc=rng.choice([k for k in DOCS if worlds[0]['table'][k]==worlds[1]['table'][k]])
            mirror_order = rng.sample([*DOCS,"none"],5)
            for branch,w in enumerate(worlds):
                gold=golds[branch]
                for noise in (0,1):
                    shown=copy.deepcopy(w)
                    if noise and (i//6)%2:
                        record=shown['table'][harmless_doc]
                        record['day']+=1 if record['day']>=shown['cut'] else -1
                    assert solve(shown)==gold
                    for lang in ('en','pt-BR'):
                        group=f"{split}-{i:04d}"
                        uid=f"{group}-{branch}-{noise}-{lang}"
                        for arm in (('A','B') if split=='train' else ('B',)):
                            stamp=(gold if gold!='none' else None) if arm=='A' else stamps[i]
                            state,q=render(shown,domain,lang,layout,order,batch[0] if (i//6)%2 else batch[noise],stamp)
                            arm_rows[arm].append(dict(id=uid,group=group,kind=kind,lang=lang,variant=branch,
                                  irrelevant=noise,domain=domain[0],layout=layout,semantic_key=hashes[branch],
                                  option_order=mirror_order,state=state,q=q,gold=gold))
        for arm,rows in arm_rows.items():
            if not rows:continue
            # Freeze a representative first block, then interleave examples so adjacent
            # batches do not generally contain the translated twins and noise variants.
            prng=random.Random(521991)
            if split=='train':
                prefix=rows[:PILOT_WORLDS*8];tail=rows[PILOT_WORLDS*8:]
                prng.shuffle(prefix);prng.shuffle(tail);rows=prefix+tail
            else:prng.shuffle(rows)
            name=f'treino-{arm}' if split=='train' else split
            with gzip.GzipFile(OUT/(name+'.jsonl.gz'),'wb',mtime=0) as f:
                for row in rows:
                    f.write((json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n').encode())

if __name__=='__main__':build()
