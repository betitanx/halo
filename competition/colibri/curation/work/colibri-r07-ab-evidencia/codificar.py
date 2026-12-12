"""Tokenize matched records with the actual Colibri Clef serializer and Halo schema."""
from functools import lru_cache
import gzip
import hashlib
import json
import sys
from types import SimpleNamespace
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from gerar import OUT,ROOT,PILOT_WORLDS

PUBLIC=ROOT/'outputs/colibri-entrega/Colibri-4B'
sys.path.insert(0,str(PUBLIC))
from contrato import validar_lote
from preparo import codificar_cabecalho
import joint_schema_model as clef
from clef_predict import encode_request

C5=ROOT/'outputs/colibri-r07-c5/C4-final'
WORK=ROOT/'work/colibri-r07-c5'
def fh(path):return hashlib.sha256(path.read_bytes()).hexdigest()
tokfile=ROOT/'work/colibri-public-rebuild/seven-run/tokenizer/tokenizer.json'
tok=Tokenizer.from_file(str(tokfile))

@lru_cache(maxsize=4096)
def cached_ids(text,add_special_tokens):
    return tuple(tok.encode(text,add_special_tokens=add_special_tokens).ids)

def tokenizar(text,add_special_tokens=False):
    # The native encoder extends its prefix list in place.
    return SimpleNamespace(input_ids=list(cached_ids(text,add_special_tokens)))

def encode(r):
    q=r['q']
    opts=[dict(id=k,texto=q['criteria'][k]) for k in r['option_order']]
    d=dict(id=r['id'],estado=r['state'],tipo=q['type'],instrucao=q['instructions'],opcoes=opts)
    validar_lote([d])
    c=codificar_cabecalho(d,tokenizar,clef.encode_record)
    keys=[opts[i]['id'] for i in c['ordem']]
    assert keys==r['option_order']
    return dict(id=r['id'],reference_tokens=len(c['tokens']),input_ids=list(c['tokens']),
                question_span=c['trecho'],option_spans=c['trechos_opcoes'],option_ids=keys,
                gold_option=keys.index(r['gold']),question_type=c['tipo'])

def output(name,rows,encoded,base):
    f=OUT/(name+'.parquet')
    pq.write_table(pa.Table.from_pylist(encoded),f,row_group_size=256,compression='zstd')
    n=[len(r['input_ids']) for r in encoded]
    order=hashlib.sha256(''.join(r['id']+'\n' for r in rows).encode()).hexdigest()
    pool=hashlib.sha256(''.join(json.dumps(r,sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows).encode()).hexdigest()
    data=dict(base,label='R07-C5-AB-'+name,scope='continuation',status='prepared',parent='R07-C5',
              rows=len(rows),pool_sha256=pool,ordered_ids_sha256=order,native_input_tokens=sum(n),reference_tokens=sum(n),
              encoded_file_sha256=fh(f),long_gold_rows=sum(len(rows[i]['q']['criteria'][r['gold']])>120 for i,r in enumerate(rows)),
              length_p50_p95_max=np.percentile(n,[50,95,100]).tolist(),tokenizer_sha256=fh(tokfile))
    (OUT/(name+'.json')).write_text(json.dumps(data,indent=2)+'\n')
    print(name,len(n),sum(n),data['length_p50_p95_max'],flush=True)

def main():
    base=json.loads((WORK/'C4.json').read_text())
    base['parent_files']={n:fh(C5/n) for n in base['parent_files']}
    for name in ('treino-A','treino-B','dev','test'):
        rows=list(map(json.loads,gzip.open(OUT/(name+'.jsonl.gz'),'rt')))
        encoded=[encode(r) for r in rows]
        for r in rows[::127]:
            native=next(encode_request(dict(state=r['state'],questions={'q':r['q']},run_id=r['id']),tok,clef))[1]
            ref=native.questions[0]
            controlled=encode(dict(r,option_order=list(ref.option_ids)))
            assert controlled['input_ids']==list(native.input_ids)
            assert list(controlled['question_span'])==list(ref.question_span)
            assert tuple(map(tuple,controlled['option_spans']))==ref.option_spans
        if name.startswith('treino'):
            cap=PILOT_WORLDS*8
            output('piloto-'+name[-1],rows[:cap],encoded[:cap],base)
            output(name,rows,encoded,base)
        else:
            print(name,len(rows),sum(r['reference_tokens'] for r in encoded),flush=True)
            (OUT/(name+'-tokens.json')).write_text(json.dumps(dict(rows=len(rows),native_tokens=sum(r['reference_tokens'] for r in encoded)))+'\n')

if __name__=='__main__':main()
