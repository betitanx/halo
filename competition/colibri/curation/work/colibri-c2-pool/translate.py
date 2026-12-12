"""Translate only original CLINC training text, locally, with an explicit PT-BR target."""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

here=Path(__file__).resolve().parent
sys.path.append(str(here/'localdeps'))
import ctranslate2
import sentencepiece as spm

class Translation:
    def __init__(self,side):
        model=here/'models'/side
        self.engine=ctranslate2.Translator(str(model.with_name(side+'-int8')),device='cpu',compute_type='int8',intra_threads=4,inter_threads=1)
        self.source=spm.SentencePieceProcessor(model_file=str(model/'source.spm'))
        self.target=spm.SentencePieceProcessor(model_file=str(model/'target.spm'))
        self.prefix=['>>pt_BR<<'] if side=='forward' else []
    def __call__(self,texts):
        inputs=[self.prefix+self.source.encode(t,out_type=str)+['</s>'] for t in texts]
        outputs=self.engine.translate_batch(inputs,beam_size=3,max_decoding_length=80,max_batch_size=32)
        return [self.target.decode(x.hypotheses[0]) for x in outputs]

def run():
    fwd,back=Translation('forward'),Translation('back')
    if '--smoke' in sys.argv:
        tests=['I would like to check my account balance.','Cancel the alarm on my cell phone.','Where did I park my car?','How long must I wait for my new credit card?']
        translated=fwd(tests)
        print(list(zip(tests,translated,back(translated))))
        return
    raw=json.loads((here.parent/'colibri-c2-estudo/clinc.json').read_text())
    groups=defaultdict(list)
    for text,intent in raw['train']+raw['oos_train']:
        groups[intent].append(text)
    rng=random.Random(90541)
    data=[]
    for label,items in sorted(groups.items()):
        rng.shuffle(items)
        data.extend((x,label) for x in items[:55])
    rng.shuffle(data)
    path=here/'translations.jsonl'
    seen={tuple(json.loads(l)[k] for k in ('en','intent')) for l in path.read_text().splitlines()} if path.exists() else set()
    todo=[(a,b) for a,b in data if (a,b) not in seen]
    with path.open('a',buffering=1) as f:
        for start in range(0,len(todo),64):
            batch=todo[start:start+64]
            texts=[t[:1].upper()+t[1:] if t else t for t,_ in batch]
            pt=fwd(texts);en=back(pt)
            for (text,intent),translated,cycle in zip(batch,pt,en,strict=True):
                f.write(json.dumps(dict(en=text,intent=intent,pt=translated,back=cycle),ensure_ascii=False)+'\n')
            if start%1024==0:print(start+len(batch),len(todo),flush=True)
if __name__=='__main__':run()
