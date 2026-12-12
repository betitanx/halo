"""Independent bilingual scenarios. Never use these stems or their variants for training."""
from datetime import date, timedelta
from policies import digest

# Each scenario provides its own statement, evidence variants and actions.
def render(family,seed,lang):
    def L(pt,en):return (pt,en)[lang=="en"]
    n=8+2*seed; a=n+4
    missing=L("O campo não foi preenchido.","The field was left blank.")
    if family=="troca":
        rule=L(f"A loja troca uma peça exatamente quando o pedido chega em até {n} dias corridos após a compra. A loja conta a diferença entre as datas e aceita o último dia. A cor da peça não interfere.",f"The shop exchanges an item exactly when the request arrives within {n} calendar days of purchase. It uses the date difference and accepts the final day. Color does not matter.")
        start=date(2028,2,19)+timedelta(days=seed); fmt="%d/%m/%Y" if lang=="pt-BR" else "%Y-%m-%d"
        facts=[]
        for offset in [n,n+1,None]:
            line=L("Compra em ","Purchased on ")+start.strftime(fmt)+L(". Data do pedido: ",". Exchange request date: ")
            facts.append(line+(missing if offset is None else (start+timedelta(days=offset)).strftime(fmt)))
        noise=L("A peça era azul.","The item was blue."); options=(L("Efetuar a troca","Exchange it"),L("Recusar a troca","Decline the exchange"),L("Confirmar a data do pedido","Ask for the request date"))
    elif family=="quorum":
        rule=L(f"Uma assembleia exige {n} votos presentes. Uma procuração regular vale um voto adicional. Pessoas assistindo por vídeo não votam. A sessão só delibera se atingir o quórum.",f"An assembly requires {n} votes present. A valid proxy counts as one additional vote. Video spectators cannot vote. A session may deliberate only if it meets quorum.")
        facts=[L(f"Presentes com voto: {n-2}. Procurações válidas: ",f"Voting attendees: {n-2}. Valid proxies: ")+str(x) for x in (2,1,missing)]
        noise=L(f"Há {a} espectadores por vídeo.",f"There are {a} video spectators."); options=(L("Deliberar hoje","Proceed today"),L("Adiar por falta de quórum","Defer for lack of quorum"),L("Verificar as procurações","Check the proxy count"))
    elif family=="audio":
        rule=L("Um arquivo só entra no programa de rádio se os dois titulares autorizarem por escrito. A revogação posterior de qualquer titular invalida sua autorização. O resumo deve ser decidido apenas com os documentos anexos.", "A recording enters a radio program only if both rights holders give written permission. A later withdrawal by either party invalidates that permission. Decide using only the attached records.")
        head=L(f"Gravação {n}. Os dois titulares enviaram cartas de autorização. O primeiro confirmou a sua. No último contato o segundo ",f"Recording {n}. Both holders sent authorization letters. The first holder reconfirmed. In the last communication the second ")
        facts=[head+s for s in (L("manteve a autorização.","confirmed permission."),L("revogou a autorização.","withdrew permission."),L("enviou uma decisão que substitui sua carta, mas está ilegível.","sent a decision superseding the letter, but that decision is illegible."))]
        noise=L("A gravação já tem capa.","The recording already has cover art."); options=(L("Incluir na programação","Include in the schedule"),L("Excluir da programação","Exclude from the schedule"),L("Pedir a decisão legível","Request a readable decision"))
    elif family=="credito":
        rule=L(f"Uma associação exige saldo de pelo menos {n} fichas para renovar a inscrição. Créditos provisórios não contam. A tesouraria soma o saldo inicial aos créditos definitivos e subtrai os débitos.",f"An association requires a balance of at least {n} tokens for renewal. Provisional credits do not count. The treasurer adds final credits to the starting balance and subtracts debits.")
        facts=[L(f"Saldo inicial {n-3}. Débitos: 2. Créditos definitivos: ",f"Starting balance {n-3}. Debits: 2. Final credits: ")+str(x) for x in (5,4,missing)]
        noise=L("Constam ainda nove créditos provisórios.","There are also nine provisional credits."); options=(L("Renovar a inscrição","Renew"),L("Indeferir por saldo","Decline for insufficient balance"),L("Consultar os créditos definitivos","Request the final credit ledger"))
    elif family=="travessia":
        rule=L(f"O barco exige pelo menos {n} minutos de intervalo entre a chegada da van e a partida. Se houver confirmação escrita de espera, aceita qualquer intervalo não negativo. O horário do trajeto de volta não interfere.",f"The boat requires a gap of at least {n} minutes between the van arrival and departure. A written hold confirmation accepts any nonnegative gap. The return trip time is irrelevant.")
        intro=L(f"A van chega às 10:00 e o barco parte às 10:{n-2:02d}. ",f"The van arrives at 10:00 and the boat departs at 10:{n-2:02d}. ")
        facts=[intro+v for v in (L("O operador confirmou por escrito a espera.","The operator confirmed the hold in writing."),L("O operador recusou a espera por escrito.","The operator declined the hold in writing."),L("O registro não informa se há confirmação de espera.","The log does not say whether a hold was confirmed."))]
        noise=L("A volta é às 15:00.","The return trip is at 15:00."); options=(L("Manter a conexão","Keep the connection"),L("Remarcar a conexão","Reschedule the connection"),L("Consultar a confirmação","Check for hold confirmation"))
    elif family=="obra":
        rule=L("O concurso aceita trabalhos individuais. Também aceita uma dupla se ambas as pessoas assinarem. Um grupo com mais de duas pessoas é sempre inelegível. A quantidade de páginas não entra nesse critério.", "The contest accepts individual work. It also accepts a pair if both people sign. A team of more than two people is always ineligible. Page count does not enter this rule.")
        prefix=L(f"Proposta {n}, exatamente dois autores. A primeira pessoa assinou. ",f"Entry {n}, exactly two authors. The first person signed. ")
        facts=[prefix+x for x in (L("Há assinatura válida da segunda pessoa.","There is a valid signature from the second person."),L("A segunda pessoa negou a assinatura.","The second person refused to sign."),L("O recorte termina antes do campo da segunda assinatura.","The scan ends before the second signature field."))]
        noise=L("O texto tem trinta páginas.","The work has thirty pages."); options=(L("Habilitar o trabalho","Admit the work"),L("Inabilitar o trabalho","Reject the work"),L("Consultar a segunda assinatura","Check the second signature"))
    elif family=="trilha":
        rule=L(f"Para o passeio, a autorização de grupo vale a partir de {n} pessoas confirmadas. Quem está apenas em lista de espera ainda não conta. O guia concede a autorização exatamente quando esse número é alcançado.",f"For the outing a group permit applies from {n} confirmed people. Waitlisted people do not count. The guide issues the permit exactly when the threshold is met.")
        facts=[L("Confirmados: ","Confirmed: ")+str(x)+L(f". Na lista de espera: {a}.",f". Waitlisted: {a}.") for x in (n,n-1,missing)]
        noise=L("O encontro será na entrada norte.","The meeting point is the north entrance."); options=(L("Emitir autorização coletiva","Issue the group permit"),L("Negar autorização coletiva","Decline the group permit"),L("Apurar o número de confirmados","Obtain the confirmed head count"))
    elif family=="visita":
        rule=L(f"A visita guiada admite no máximo {n} visitantes por sala. Os dois monitores da equipe não são visitantes. Se a contagem ultrapassar o limite, desdobre o grupo; se couber, mantenha-o junto.",f"A guided visit allows at most {n} visitors per room. The two staff monitors are not visitors. Split the group if it exceeds the limit; otherwise keep it together.")
        facts=[L("Pessoas que vão entrar, incluindo os dois monitores: ","People entering, including both monitors: ")+str(x) for x in (n+2,n+3,missing)]
        noise=L("O segundo monitor trouxe um mapa.","The second monitor brought a map."); options=(L("Manter um grupo","Keep one group"),L("Dividir entre salas","Divide across rooms"),L("Pedir a contagem de pessoas","Request the head count"))
    else:raise ValueError(family)
    question=L("À luz do regulamento e dos fatos, qual é a decisão?","Given the policy and the facts, which decision follows?")
    return rule,facts,noise,options,question

def records():
    for family in ("troca","quorum","audio","credito","travessia","obra","trilha","visita"):
        for seed in range(4):
            for lang in ("pt-BR","en"):
                rule,facts,noise,options,instruction=render(family,seed,lang)
                # The same case in both languages has the same group id.
                group=digest(f"external-scenarios-v1/{family}/{seed}")
                labels=["a","b","c"]
                offset=int(digest(family+str(seed))[:5],16)%3
                labels=labels[offset:]+labels[:offset]; criteria=dict(zip(labels,options))
                fourth=seed%3
                for i,text in enumerate(facts+[facts[fourth]+" "+noise]):
                    yield {"id":digest(group+lang+str(i)),"group":group,"language":lang,"source":"reserved_scenarios","stratum":family,
                           "state":rule+"\n"+text,"questions":{"q":{"type":"choice","instructions":instruction,"criteria":criteria}},
                           "expected":{"q":labels[i if i<3 else fourth]},"provenance":{"variant":i,"meaning":("pass","fail","ask")[i if i<3 else fourth]}}
