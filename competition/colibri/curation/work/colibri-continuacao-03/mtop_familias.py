from pathlib import Path
mod=Path(__file__).with_name('passagem_unica.py')
code=mod.read_text()
exec(compile(code.split('# True parallel')[0],str(mod),'exec'),globals())
records=groups(list)
for r in table(parquet('mtop','train')):records[r['idx']].append(r['question'])
eligible={r['group'] for r in loadgz(BASE/'passagem-limpa.gz') if r['source']=='mtop'}
candidates=[({'source':'mtop','group':i},records[i]) for i in sorted(eligible)]
scan=code[code.index('matcher='):code.index("srows=[r ")]
exec(compile(scan,str(mod),'exec'),globals())
(BASE/'mtop-familias-bloqueadas.json').write_text(json.dumps(sorted(candidates[i][0]['group'] for i in hits)))
print(len(hits))
