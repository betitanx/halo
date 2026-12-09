"""Pack label-free tokenizer inputs. Keep the field-to-option mapping with the local scorer."""
import argparse
from pathlib import Path
from hashlib import sha256
import gzip
import json
from tempfile import TemporaryDirectory
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from eval_prompt import state_prefix,decision,markers,canonical_question

schema=pa.schema({'uid':pa.binary(32),'input_ids':pa.list_(pa.int32()),'choices':pa.int16(),'n':pa.int32()})
def build(name,rows,target,tok,codes):
    unique=set();pending=[];nrows=0;fields=0;total_tokens=0
    with TemporaryDirectory(dir=target) as tmp:
        out=Path(tmp)/(name+'.parquet')
        with pq.ParquetWriter(out,schema,compression='zstd') as w,gzip.open(target/(name+'-map.jsonl.gz'),'wt',compresslevel=2) as m:
            def flush():
                pairs=tok.encode_batch([v[1] for v in pending])
                vals=sorted([dict(uid=uid,input_ids=enc.ids,choices=n,n=len(enc.ids)) for (uid,_,n),enc in zip(pending,pairs,strict=True)],key=lambda r:r['n'])
                w.write_table(pa.Table.from_pylist(vals,schema=schema))
                pending.clear()
                return sum(v['n'] for v in vals)
            for r in rows:
                nrows+=1;e=r['_evaluation'];prefix=state_prefix(r['state']);key=sha256(prefix.encode()).digest()
                meta={'run_id':e['run_id'],'catalog_id':e['catalog_id'],'questions':{}}
                for nameq,q in r['questions'].items():
                    q=canonical_question(q);fields+=1;tail,keys=decision(key.hex(),q,codes);uid=sha256(key+tail.encode()).digest()
                    meta['questions'][nameq]=[uid.hex(),q['type'],keys]
                    if uid not in unique:
                        unique.add(uid);pending.append((uid,prefix+tail,len(keys)))
                        if len(pending)>=512:total_tokens+=flush()
                m.write(json.dumps(meta,ensure_ascii=False,separators=(',',':'))+'\n')
            if pending:total_tokens+=flush()
        out.replace(target/out.name)
    meta=dict(requests=nrows,fields=fields,distinct=len(unique),tokens=total_tokens,marker_ids=[x[1] for x in codes],
              qwen_revision='15852e8c16360a2fea060d615a32b45270f8a8fc')
    (target/(name+'.json')).write_text(json.dumps(meta)+'\n')
    print(name,nrows,fields,len(unique),total_tokens,flush=True)


def make_native(name,rows,target,codes):
    with gzip.open(target/(name+'-native.jsonl.gz'),'wt') as f:
        for r in rows:
            h=sha256(state_prefix(r['state']).encode()).hexdigest()
            questions={}
            for k,v in r['questions'].items():
                q=canonical_question(v);_,order=decision(h,q,codes)
                q["criteria"]={opt:q["criteria"][opt] for opt in order};questions[k]=q
            f.write(json.dumps(dict(run_id=r['_evaluation']['run_id'],state=r['state'],questions=questions),ensure_ascii=False)+'\n')

def main():
    p=argparse.ArgumentParser()
    cases=p.add_mutually_exclusive_group(required=True)
    cases.add_argument("--cases",type=Path)
    cases.add_argument("--suite",type=Path)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--native",action="store_true")
    args=p.parse_args();target=args.out;target.mkdir(exist_ok=True,parents=True)
    tok=Tokenizer.from_file(str(args.tokenizer))
    codes=markers(lambda s:tok.encode(s,add_special_tokens=False).ids)
    def rows():
        if args.suite:
            from decision_index.suite.io import Suite
            return Suite(args.suite,edition="0.3").rows(apply_exclusions=True)
        def read():
            with args.cases.open() as f:
                yield from (json.loads(line) for line in f)
        return read()
    build(args.name,rows(),target,tok,codes)
    if args.native:
        make_native(args.name,rows(),target,codes)

if __name__=="__main__":main()
