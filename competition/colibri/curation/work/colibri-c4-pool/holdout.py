"""Unseen settings and wording. A label is derived from the deadline and an explicit override."""
import random
from cases import LANGS,make
from natural import natural_rows

def heldout():
    for name in ('jitsi','excalidraw'):
        yield from natural_rows(name,make)
    # Two original held-out genres: a baggage locker and a print subscription.
    # The same per-case cutoff is presented in four boundary conditions and two languages.
    used=set()
    for i in range(128):
        rng=random.Random(f'c4/sealed/threshold/{i}')
        locker=i%2==0
        inclusive=(i//2)%2==0
        cap=rng.randrange(5,93)
        while (locker,inclusive,cap) in used:cap=rng.randrange(5,93)
        used.add((locker,inclusive,cap))
        for variant,(offset,override) in enumerate(((-1,False),(0,False),(1,False),(1,True))):
            actual=cap+offset
            for l,lang in enumerate(LANGS):
                if locker:
                    bound=(f'up to and including {cap} hours' if inclusive else f'under {cap} hours',
                           f'até {cap} horas, inclusive' if inclusive else f'por menos de {cap} horas')[l]
                    state=(f'The station offers complimentary locker use for {bound}. The counter shows {actual} hours. ',
                           f'A estação oferece guarda-volumes gratuito {bound}. O contador aponta {actual} horas. ')[l]
                    if l and inclusive:state=state.replace('gratuito até','gratuito por até')
                    state+=(('A waiver signed by the manager grants this stay for free regardless of duration.' if override else 'No special waiver was signed.'),
                            ('Uma cortesia assinada pela gerência cobre a estadia, seja qual for a duração.' if override else 'A gerência não concedeu cortesia.'))[l]
                    inst=('Does this stay qualify for free storage?','Esta estadia tem direito à gratuidade?')[l]
                    yes=(actual<=cap if inclusive else actual<cap) or override
                else:
                    bound=(f'{cap} issues or more' if inclusive else f'anything over {cap} issues',
                           f'{cap} edições ou mais' if inclusive else f'mais de {cap} edições')[l]
                    state=(f'The print subscription earns a binder for {bound}. The customer ordered {actual} issues. ',
                           f'A assinatura dá direito a uma pasta para pedidos de {bound}. A pessoa pediu {actual} edições. ')[l]
                    state+=(('The binder offer has been withdrawn for this order by agreement.' if override else 'The offer is active for this order.'),
                            ('Por acordo, o benefício foi retirado deste pedido.' if override else 'O benefício está em vigor para este pedido.'))[l]
                    inst=('Is a binder included in this order?','Este pedido dá direito a uma pasta?')[l]
                    yes=(actual>=cap if inclusive else actual>cap) and not override
                choices=(('Yes','No','Insufficient information'),('Sim','Não','Informações insuficientes'))[l]
                yield make('threshold_test','lockers' if locker else 'subscriptions',i,variant,lang,state,inst,choices,int(not yes),
                           dict(value=actual,bound=cap,inclusive=inclusive,override=override))
    # New vocabulary, settings and response options for the two equivalent readings.
    from cases import NAMES,TAGS
    for i in range(64):
        rng=random.Random('c4/holdout/prose/'+str(i));who,other=rng.sample(NAMES,2);room,other_room=rng.sample(TAGS,2)
        joint=i%2==0
        for x in (False,True):
            for style in (0,1):
                for l,lang in enumerate(LANGS):
                    if joint:
                        en=('To release a translation, its author and the editor must both sign.','A translation goes out only once it has two signatures, one from its author and the other from the editor.')[style]
                        pt=('Para divulgar uma tradução é preciso a assinatura de quem traduziu e de quem editou.','Uma tradução só sai depois de receber dois avais: o de quem traduziu e o de quem editou.')[style]
                        obs=(('The author signed. ','Neither the author’s signature nor the editor’s is a substitute for the other. The author signed. ')[style]+('The editor signed too.' if x else 'The editor explicitly declined to sign.'),
                             ('Quem traduziu já assinou. ','Os dois avais são individuais. Quem traduziu já assinou. ')[style]+('A edição também deu seu aval.' if x else 'A edição recusou expressamente o aval.'))[l]
                        q=(f'Can {who} publish {room} now?',f'{who} pode divulgar {room} agora?')[l]
                    else:
                        en=('For the exchange, either a stamped receipt or an entry on the guest list is sufficient.','The counter honours either form of proof: a stamped receipt will do, as will a guest list entry.')[style]
                        pt=('A troca pode ser feita com recibo carimbado ou com o nome na lista de convidados.','O balcão aceita duas formas de comprovação para a troca. Tanto o recibo com carimbo quanto o nome na lista bastam.')[style]
                        obs=(('There is no receipt. ','The receipt never turned up. ')[style]+('The name is on the guest list.' if x else 'The name was checked and is absent from the guest list.'),
                             ('Não há recibo. ','O recibo não apareceu. ')[style]+('O nome consta na lista de convidados.' if x else 'A lista de convidados foi conferida e o nome não consta.'))[l]
                        q=(f'Is {who} eligible for the exchange at {room}?',f'{who} tem direito à troca em {room}?')[l]
                    policy=(en,pt)[l]
                    state='\n'.join([policy,f'{who} ({room}). '+obs,(f'{other} submitted a separate request at {other_room}.',f'{other} apresentou um pedido separado em {other_room}.')[l]])
                    opts=(('It can proceed','It is ineligible','There is insufficient evidence'),('Pode prosseguir','Não atende ao critério','Faltam evidências'))[l]
                    yield make('prose_test','translation' if joint else 'exchange',i,int(x)*2+style,lang,state,q,opts,int(not x),
                               dict(eligible=x,style=style))
