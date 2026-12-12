"""Share the semantic epoch across both native model renderers; meter the actual microbatches."""
from collections import Counter
import gzip
import hashlib
import json
import math
import sys
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from select_pool import HERE,OUT,DEST,W,sha,readlines,write,save,digest
sys.path.insert(0,str(W/'colibri-c2-pool'))
from pack import render
sys.path.insert(0,str(W/'colibri-r07-c3/code07'))
from clef_batches import plan_update

def meter(lengths,batch):
    if batch==2:return dict(padded=sum(2*max(lengths[i:i+2]) for i in range(0,len(lengths),2)))
    padded=critical=rounds=0
    for i in range(0,len(lengths),64):
        for ranks in plan_update(lengths[i:i+64],i,2):
            positions=[b.padded_positions for b in ranks]
            padded+=sum(positions);critical+=max(positions);rounds+=1
    return dict(padded=padded,critical=critical,rounds=rounds)

def verify_file(path,allrows,index,tag):
    n=0;token_count=0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
        for encoded in batch.to_pylist():
            ref=allrows[n];assert encoded['id']==ref['id']
            assert encoded['gold_option']==index[n]
            size=len(encoded['input_ids']);token_count+=size
            assert 0<=encoded['gold_option']<len(ref['questions']['q']['criteria'])
            if tag=='R03':assert encoded['row_index']==n and len(encoded['candidate_token_ids'])==len(ref['questions']['q']['criteria'])
            else:
                assert len(encoded['option_spans'])==len(encoded['option_ids'])==len(ref['questions']['q']['criteria'])
                assert all(0<=a<b<=size for a,b in [encoded['question_span'],*encoded['option_spans']])
            n+=1
    assert n==len(allrows)
    return token_count

def main(input_pool=HERE/'selecionadas.jsonl.gz',destination=DEST,stage=HERE/'packing',reserve=DEST/'reserva.jsonl.gz'):
    rows=list(readlines(input_pool));assert len(rows)==36864
    stage.mkdir(exist_ok=True)
    tags=('R03','R07');hist=OUT/'colibri-c3'
    schemas={tag:pq.read_schema(hist/(tag+'.parquet')) for tag in tags}
    writers=[pq.ParquetWriter(stage/(tag+'.parquet'),schemas[tag],compression='zstd') for tag in tags]
    lens=[[],[]];gold=[[],[]];ordered=[];histograms=[Counter(),Counter()]
    try:
        for start in range(0,len(rows),2048):
            window=[]
            for i,r in enumerate(rows[start:start+2048],start):
                small,big=render(r,i)
                assert max(len(small['input_ids']),len(big['input_ids']))<=4096
                window.append((r,small,big))
            window.sort(key=lambda z:(len(z[2]['input_ids']),len(z[1]['input_ids']),z[0]['id']))
            blocks=[window[i:i+64] for i in range(0,len(window),64)]
            blocks.sort(key=lambda g:digest('block/'+g[0][0]['id']))
            for g in blocks:
                g.sort(key=lambda z:(len(z[1]['input_ids']),len(z[2]['input_ids'])))
                for r,a,b in g:
                    a['row_index']=len(ordered);ordered.append(r)
                    for j,enc in enumerate((a,b)):
                        lens[j].append(len(enc['input_ids']));gold[j].append(enc['gold_option']); histograms[j][r['stratum']]+=len(enc['input_ids'])
            for j,tag in enumerate(tags):
                result=[z[j+1] for block in blocks for z in block]
                writers[j].write_table(pa.Table.from_pylist(result,schema=schemas[tag]),row_group_size=512)
            print('packed',len(ordered),flush=True)
    finally:
        for writer in writers:writer.close()
    save(stage/'decisoes.jsonl.gz',ordered)
    pool_sha=sha(stage/'decisoes.jsonl.gz');idsha=digest(''.join(r['id']+'\n' for r in ordered))
    result={}
    for j,tag in enumerate(tags):
        file=stage/(tag+'.parquet');source=hist/(tag+'-C3/final')
        receipt=hist/('recibo.json' if tag=='R03' else 'R07-C3/recibo.json')
        info=json.loads(receipt.read_bytes())
        for name,hash_ in info['weights_sha256'].items():assert sha(source/name)==hash_
        total=verify_file(file,ordered,gold[j],tag);assert total==sum(lens[j])
        ver=info['base_revision']; parent=info['weights_sha256']
        report=dict(label=tag+' - C4',scope='continuation',parent=tag+'-C3',parent_files=parent,revision=ver,rows=len(ordered),pool_sha256=pool_sha,ordered_ids_sha256=idsha,native_input_tokens=total,reference_tokens=sum(lens[0]),long_gold_rows=sum(x>=26 for x in gold[j]),encoded_file_sha256=sha(file),max_length=max(lens[j]))
        write(stage/(tag+'.json'),report)
        reference=pc.list_value_length(pq.read_table(hist/(tag+'.parquet'),columns=['input_ids']).column(0)).to_pylist()
        actual=meter(lens[j],2 if j==0 else 64);previous=meter(reference,2 if j==0 else 64)
        ratios={'rows':len(rows)/len(reference),'native':total/sum(reference),**{k:v/previous[k] for k,v in actual.items()}}
        # Higher of time ratios at previous paid throughput, not a new GPU measurement.
        elapsed=(17.1,18.69)[j]*max(ratios.values());price=(3.613392,7.226784)[j]
        clock=[elapsed+4,elapsed/.85+5]
        result[tag]=dict(native=total,tokens_by_family=histograms[j],positions=actual,c3_positions=previous,c3_relative=ratios,
                         p50_p95_p99_max=np.percentile(lens[j],[50,95,99,100]).tolist(),steps=len(rows)//(8,64)[j],
                         minutes=clock,projected_usd=[m*price/60 for m in clock],upper_budget=(2.2,4.3)[j],
                         within_window=clock[1]<=35 and total<=(7200000,14500000)[j] and clock[1]*price/60<=(2.2,4.3)[j])
    for p in stage.iterdir():
        target=destination/p.name
        if target.exists() and sha(target)!=sha(p):raise ValueError('another frozen version already exists: '+str(target))
        p.replace(target)
    report=dict(rows=len(ordered),languages=Counter(r['language'] for r in ordered),families=Counter(r['stratum'] for r in ordered),
                groups_by_family={s:len({r['group'] for r in ordered if r['stratum']==s}) for s in {r['stratum'] for r in ordered}},
                candidate_pool_sha256=pool_sha,inputs_sha256=sha(input_pool),ordered_ids_sha256=idsha,
                evaluation_sha256=sha(reserve),runs=result,cloud_spent=0)
    write(destination/'medicao.json',report)
    print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
