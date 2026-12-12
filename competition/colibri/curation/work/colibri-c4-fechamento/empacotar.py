"""Write and read back each candidate using its existing Halo input schema."""
from pathlib import Path
import hashlib,json,sys
import pyarrow as pa
import pyarrow.parquet as pq
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'colibri-c4-pool'))
from pack_epoch import render,verify_file
from select_pool import readlines,sha
out=here.parents[1]/'outputs'; dest=out/'colibri-c4-fechamento'
measure=json.loads((dest/'medicao.json').read_text())
for j,model in enumerate(('R03','R07')):
    stats=measure['modelos'][model]; path=dest/(model+'-C4.jsonl.gz')
    rows=list(readlines(path)); labels=[]; reference_count=0; tokens=0
    schema=pq.read_schema(out/'colibri-c3'/(model+'.parquet'))
    target=dest/(model+'-C4.parquet'); temporary=target.with_suffix('.partial')
    with pq.ParquetWriter(temporary,schema,compression='zstd') as writer:
        for start in range(0,len(rows),512):
            native=[]
            for offset,r in enumerate(rows[start:start+512],start):
                encoded=render(r,offset)[j]
                labels.append(encoded['gold_option'])
                reference_count+=encoded.get('reference_tokens',len(encoded['input_ids']))
                tokens+=len(encoded['input_ids'])
                native.append(encoded)
            writer.write_table(pa.Table.from_pylist(native,schema=schema))
    assert tokens==stats['tokens']==verify_file(temporary,rows,labels,model)
    temporary.replace(target)
    parentdir=out/'colibri-c3'
    receipt=parentdir/('recibo.json' if model=='R03' else 'R07-C3/recibo.json')
    receipt=json.loads(receipt.read_text())
    for name,checksum in receipt['weights_sha256'].items():
        assert sha(parentdir/(model+'-C3')/'final'/name)==checksum
    m=dict(label=model+' - C4',scope='continuation',status='prepared',parent=model+'-C3',parent_files=receipt['weights_sha256'],
           revision=receipt['base_revision'],rows=len(rows),pool_sha256=sha(path),
           ordered_ids_sha256=hashlib.sha256(''.join(r['id']+'\n' for r in rows).encode()).hexdigest(),
           native_input_tokens=tokens,reference_tokens=reference_count,encoded_file_sha256=sha(target))
    (dest/(model+'-C4-manifesto.json')).write_text(json.dumps(m,indent=2)+'\n')
    print(model,tokens,len(rows),flush=True)
