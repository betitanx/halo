from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import shutil
p=Path(__file__).resolve().parent/'fontes'
sources={'bank':('PolyAI/banking77','1846984189f2bc0ac51c6fc3a600fa9e1714e0c6',['data/train-00000-of-00001.parquet','data/test-00000-of-00001.parquet']), 'quartz':('allenai/quartz','28c1dbb56caf81799296cb17892fa73402e23464',['data/'+k+'-00000-of-00001.parquet' for k in ['train','test','validation']]),'when':('nvidia/When2Call','0582f7749df63a96fdc3070932e83e72396ace53',['train/when2call_train_pref.jsonl','test/when2call_test_mcq.jsonl','test/when2call_test_llm_judge.jsonl'])}
def download(item):
 n,repo,rev,f=item
 path=p/n/Path(f).name
 if path.exists():return
 path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix('.part')
 with urlopen('https://huggingface.co/datasets/'+repo+'/resolve/'+rev+'/'+f,timeout=60) as r,tmp.open('wb') as out:shutil.copyfileobj(r,out)
 tmp.rename(path)
if __name__=='__main__':
 with ThreadPoolExecutor(6) as ex:list(ex.map(download,[(n,r,h,f) for n,(r,h,fs) in sources.items() for f in fs]))
