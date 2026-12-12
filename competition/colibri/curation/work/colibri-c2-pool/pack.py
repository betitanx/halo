"""Render a shared epoch in each native format and verify serialized tensors against decision labels."""
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

here=Path(__file__).resolve().parent
work=here.parent
out=work.parent/'outputs/colibri-c2-pool'
parents=out.parent/'colibri-continuacao-public-03'
env={'__file__':str(work/'colibri-continuacao-03/medir.py')}
exec(compile(Path(env['__file__']).read_text().split('candidate=d/')[0],env['__file__'],'exec'),env)
e=env['env']
tok=env['tok']
codes=env['codes']
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,value):
    (out/name).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
def render(r,i):
    rid=r['id'];q=r['questions']['q'];gold=r['expected']['q']
    pre=e['state_prefix'](r['state'])
    suf,keys=e['decision'](hashlib.sha256(pre.encode()).hexdigest(),q,codes)
    ids=tok.encode(pre+suf,add_special_tokens=False).ids
    small=dict(id=rid,input_ids=ids,candidate_token_ids=[c[1] for c in codes[:len(keys)]],gold_option=keys.index(gold),row_index=i)
    field,seq=e['pergunta_clef'](dict(tipo='choice',instrucao=q['instructions'],opcoes=[dict(id=k,texto=q['criteria'][k]) for k in keys]))
    enc=e['g']['encode_record'](e['encode'],dict(state=r['state'],questions={'decisao':field}),max_length=100000)
    q4=enc.questions[0]
    target=q4.option_ids.index(seq[keys.index(gold)])
    assert field['criteria'][q4.option_ids[target]]['id']==gold
    big=dict(id=rid,reference_tokens=len(ids),input_ids=enc.input_ids,gold_option=target,question_span=q4.question_span,option_spans=q4.option_spans,option_ids=q4.option_ids)
    return small,big

def main():
    out.mkdir(exist_ok=True)
    table=json.loads((parents/'treino-concluido.json').read_bytes())
    groups=Counter();langs=Counter();origins=set();groups_hover=set();positions=defaultdict(Counter);titles=set();states=set()
    writers={};buffers=[[],[]];lens=[[],[]];tokens_family=defaultdict(lambda: [0,0]);ordered=[];gold=[[],[]];caps=Counter()
    files=[out/(t+'.parquet') for t in ('R03','R07')]
    def flush():
        for i,buf in enumerate(buffers):
            if not buf:continue
            t=pa.Table.from_pylist(buf)
            if i not in writers:writers[i]=pq.ParquetWriter(files[i],t.schema,compression='zstd')
            writers[i].write_table(t);buf.clear()
    with (here/'selection.jsonl').open() as fin,gzip.GzipFile(filename=str(out/'decisoes.jsonl.gz'),mode='wb',mtime=0) as gz:
        for line in fin:
            r=json.loads(line);a,b=render(r,len(ordered))
            if max(len(a['input_ids']),len(b['input_ids']))>4096:
                caps[r['source']]+=1;continue
            st=' '.join(r['state'].casefold().split())
            assert st not in states and (r['source'],r['source_id']) not in origins
            states.add(st);origins.add((r['source'],r['source_id']))
            if r['source']=='hover':
                provenance=r['provenance']
                sibling=(provenance['hpqa_id'],provenance['label'])
                assert sibling not in groups_hover
                groups_hover.add(sibling);titles.update(provenance['wiki_titles'])
            groups[r['source']]+=1;langs[r['language']]+=1
            positions[r['source']][a['gold_option']]+=1
            ordered.append(r['id'])
            for i,x in enumerate((a,b)):
                lens[i].append(len(x['input_ids']));tokens_family[r['source']][i]+=lens[i][-1];buffers[i].append(x);gold[i].append(x['gold_option'])
            gz.write(line.encode())
            if len(buffers[0])>=512:flush()
        flush()
    for wr in writers.values():wr.close()
    assert len(ordered)==len(set(ordered))
    order=hashlib.sha256(''.join(x+'\n' for x in ordered).encode()).hexdigest()
    pool_sha=sha(out/'decisoes.jsonl.gz')
    native={};costs={}
    for i,tag in enumerate(('R03','R07')):
        path=files[i]
        parent=table[tag]
        for name,digest in parent['weights_sha256'].items():assert sha(parents/tag/'final'/name)==digest
        current=0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512,columns=['id','input_ids','gold_option']):
            n=len(batch)
            assert batch[0].to_pylist()==ordered[current:current+n] and pc.list_value_length(batch[1]).to_pylist()==lens[i][current:current+n]
            assert batch[2].to_pylist()==gold[i][current:current+n]
            current+=n
        assert current==len(ordered)
        arr=lens[i];total=sum(arr)
        native[tag]=dict(tokens=total,p50=int(np.percentile(arr,50)),p95=int(np.percentile(arr,95)),max=max(arr))
        by_tok=total/parent['native_tokens']
        by_row=len(ordered)/parent['examples']
        costs[tag]={unit:dict(minutes=round(parent['elapsed_first_to_complete_s']*ratio/60,2),usd=round(parent['training_usd']*ratio,4)) for unit,ratio in [('tokens',by_tok),('decisions',by_row)]}
        save(tag+'.json',dict(rows=len(ordered),scope='continuation',pool_sha256=pool_sha,ordered_ids_sha256=order,native_input_tokens=total,reference_tokens=sum(lens[0]),encoded_file_sha256=sha(path),revision=parent['base_revision'],parent_files=parent['weights_sha256'],long_gold_rows=sum(k>=26 for k in gold[0])))
    with (out/'wikipedia.tsv').open('w') as f:
        f.write('article\turl\tauthors_history\n')
        for t in sorted(titles):
            url='https://en.wikipedia.org/wiki/'+quote(t.replace(' ','_'),safe='()')
            f.write(t+'\t'+url+'\t'+url+'?action=history\n')
    save('manifesto.json',dict(rows=len(ordered),families=groups,languages=langs,native=native,tokens_by_source_R03_R07=tokens_family,removed_over_4096=caps,sha256=pool_sha,ordered_ids_sha256=order,position_counts=positions,estimated_c1_costs=costs,source_sha256=json.loads((out.parent/'colibri-c2-custos.json').read_bytes())['input_sha256'],wiki_db_sha256=sha(work/'colibri-public-rebuild/artifacts/benchmark-suite/raw/hover/wiki_wo_links.db'),passages_per_model=1,provenance_excluded_from_inputs=True))
    print(len(ordered),groups,langs,native,costs,flush=True)
if __name__=='__main__':main()
