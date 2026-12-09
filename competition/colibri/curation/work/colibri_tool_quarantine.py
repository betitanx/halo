"""Link API identities across ToolRet and Glaive independently of the casing and JSON rendering."""
from collections import Counter
import gzip,json,re
from pathlib import Path
import pyarrow.parquet as pq
from decision_index.suite.io import Suite
D=Path(__file__).resolve().parent;A=D/"colibri-public-rebuild"
def names(tree):
    if isinstance(tree,dict):
        if "name" in tree and ("parameters" in tree or "description" in tree):
            if isinstance(tree["name"],str):yield tree["name"].casefold()
        for value in tree.values():yield from names(value)
    elif isinstance(tree,list):
        for value in tree:yield from names(value)
    elif isinstance(tree,str) and '"name"' in tree:
        yield from (s.casefold() for s in re.findall(r'"name"\s*:\s*"([\w.-]+)"',tree))
function_names=set()
for r in Suite(A/'suite-0.3',edition='0.3').rows(apply_exclusions=True):
    if r['_evaluation']['catalog_id']==2:
        function_names.update(names(r['state']));function_names.update(names(r['questions']))
old=pq.ParquetFile(D.parent/'outputs/colibri-pool-oficial.parquet')
blocked=set()
for b in old.iter_batches(columns=['id','source','prompt'],batch_size=4096):
    for rid,src,p in zip(*(x.to_pylist() for x in b.columns),strict=True):
        if src=='glaive' and function_names.intersection(names(p)):blocked.add(rid)
print('toolret tools',len(function_names),'glaive rows sharing an API identifier',len(blocked))
(A/'toolret-identity-quarantine.json').write_text(json.dumps(sorted(blocked))+'\n')
