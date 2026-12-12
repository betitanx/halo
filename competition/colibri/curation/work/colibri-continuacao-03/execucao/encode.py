from pathlib import Path
import hashlib,json,gzip
import pyarrow as pa
import pyarrow.parquet as pq
root=Path(__file__).resolve().parent; p=root.parent; out=p.parent.parent/'outputs/colibri-continuacao-public-03'
env={'__file__':str(p/'medir.py')};exec(compile((p/'medir.py').read_text().split('candidate=d/')[0],str(p/'medir.py'),'exec'),env)
e=env['env'];tok=env['tok'];codes=env['codes']
m=json.loads((out/'manifesto-passagem-unica.json').read_text())
def dh(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
source=out/m['file'];assert dh(source)==m['sha256']
writers={};batch0=[];batch1=[];cnt=[0,0];order=hashlib.sha256();ng=0
for i,l in enumerate(gzip.open(source,'rt')):
 r=json.loads(l);rid=r['id'];order.update((rid+'\n').encode());gold=r['expected']['q'];q=r['questions']['q']
 prefix=e['state_prefix'](r['state']);suffix,keys=e['decision'](hashlib.sha256(prefix.encode()).hexdigest(),q,codes)
 ids=tok.encode(prefix+suffix,add_special_tokens=False).ids;ref=len(ids);ng+=keys.index(gold)>=26
 batch0.append(dict(id=rid,input_ids=ids,candidate_token_ids=[c[1] for c in codes[:len(keys)]],gold_option=keys.index(gold),row_index=i))
 field,seq=e['pergunta_clef'](dict(tipo='choice',instrucao=q['instructions'],opcoes=[dict(id=k,texto=q['criteria'][k]) for k in keys]))
 enc=e['g']['encode_record'](e['encode'],dict(state=r['state'],questions={'decisao':field}),max_length=100000);question=enc.questions[0]
 target=question.option_ids.index(seq[keys.index(gold)])
 assert field['criteria'][question.option_ids[target]]['id']==gold and max(ref,len(enc.input_ids))<=4096
 batch1.append(dict(id=rid,reference_tokens=ref,input_ids=enc.input_ids,gold_option=target,question_span=question.question_span,option_spans=question.option_spans,option_ids=question.option_ids))
 cnt[0]+=ref;cnt[1]+=len(enc.input_ids)
 if len(batch0)==512 or i+1==m['rows_per_epoch']:
  for tag,rows in [('R03',batch0),('R07',batch1)]:
   t=pa.Table.from_pylist(rows)
   if tag not in writers:writers[tag]=pq.ParquetWriter(root/'data'/(tag+'.parquet'),t.schema,compression='zstd')
   writers[tag].write_table(t);rows.clear()
for wr in writers.values():wr.close()
assert cnt==[m['native_input_tokens'][k] for k in ['R03','R07']] and order.hexdigest()==m['ordered_ids_sha256_newline_delimited'] and i+1==m['rows_per_epoch']
for idx,tag in enumerate(['R03','R07']):
 lineage=json.loads((out/'linhagem.json').read_text())[tag]
 obj=dict(rows=i+1,scope='continuation',pool_sha256=m['sha256'],ordered_ids_sha256=order.hexdigest(),native_input_tokens=cnt[idx],reference_tokens=cnt[0],encoded_file_sha256=dh(root/'data'/(tag+'.parquet')),revision=lineage['base_revision'],parent_files=lineage['initialization_files_sha256'],long_gold_rows=ng)
 (root/'data'/(tag+'.json')).write_text(json.dumps(obj))
print(cnt,i+1,ng,flush=True)
