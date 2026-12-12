from pathlib import Path
from collections import Counter, defaultdict
from itertools import chain
import gzip
import hashlib
import json
import re
import unicodedata

import ahocorasick
import pyarrow.parquet as pq

here = Path(__file__).resolve().parent
work = here.parent
outputs = work.parent / 'outputs'
stage = outputs / 'colibri-continuacao-public-03'
gsm = here / 'fontes/gsm8k'
revision = '740312add88f781978c0658806c59bc2815b9866'

def hash_text(text):
    return hashlib.sha256(text.encode()).hexdigest()

def norm(text):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold()))

def read_rows(path):
    with gzip.open(path, 'rt') as stream:
        yield from map(json.loads, stream)

def packed(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'))

gold_rows = pq.read_table(gsm / 'train.parquet').to_pylist()
pool = []
seen = set()
for i, row in enumerate(gold_rows):
    text = row['question']
    answer = row['answer'].rsplit('####', 1)[-1].strip().replace(',', '')
    key = norm(text)
    if not re.fullmatch('[0-9]+', answer) or key in seen:
        continue
    seen.add(key)
    row_id = hash_text('gsm8k-c1/' + key)
    if int(row_id[:8], 16) % 10 == 0:
        continue
    pool.append((row_id, text, str(int(answer)), i))

# Hash sampling happens before any overlap check or formatting.
pool = sorted(pool)[:3800]
anchors = defaultdict(list)
for i, (_, question, _, _) in enumerate(pool):
    words = norm(question).split()
    spans = {' '.join(words[j:j + 13]) for j in range(len(words) - 12)} or {' '.join(words)}
    for s in spans:
        anchors[' ' + s + ' '].append(i)
matcher = ahocorasick.Automaton()
for span, owners in anchors.items():
    matcher.add_word(span, owners)
matcher.make_automaton()
del anchors
hits = defaultdict(set)
counts = Counter()
def check(text, source):
    for _, ids in matcher.iter(' ' + norm(text) + ' '):
        hits[source].update(ids)
    counts[source] += 1

test = work / 'colibri-public-rebuild/data/sources/gsm8k/main/test-00000-of-00001.parquet'
for text in pq.read_table(test, columns=['question']).column(0).to_pylist():
    check(text, 'gsm8k_test')
for path in sorted((work / 'colibri-public-rebuild/suite-0.3').glob('*rows.jsonl.gz')):
    for r in read_rows(path):
        check(packed([r.get('state', ''), r.get('questions', {})]), 'public')
for name in ('expanded', 'rss', 'reserve', 'dev'):
    for r in read_rows(work / 'colibri-expanded' / (name + '.gz')):
        check(packed([r.get('state', ''), r.get('questions', {})]), 'panels')
core = list(read_rows(stage / 'decisoes.jsonl.gz'))
for r in core:
    check(packed([r['state'], r['questions']]), 'core')
for batch in pq.ParquetFile(outputs / 'colibri-2b-treino.parquet').iter_batches(batch_size=3072, columns=['prompt']):
    for text in batch.column(0).to_pylist():
        check(text, 'prior')
assert counts['prior'] == 888200 and counts['public'] == 158028 and counts['gsm8k_test'] == 1319
blocked = set().union(*hits.values())
clean = [row for i, row in enumerate(pool) if i not in blocked]
# Match the number of digits across options and use each value once as gold in
# each four-question group. Sorted hashes give reproducible label permutations.
buckets = defaultdict(list)
groups = []
for row in clean:
    answer = row[2]
    bucket = buckets[len(answer)]
    bucket.append(row)
    selected = {}
    for cand in bucket:
        selected.setdefault(cand[2], cand)
        if len(selected) == 4:
            break
    if len(selected) != 4:
        continue
    group = list(selected.values())
    groups.append(group)
    for cand in group:
        bucket.remove(cand)
    if len(groups) == 512:
        break
assert len(groups) == 512
added = []
for group in groups:
    for row_id, question, gold, idx in group:
        vals = sorted([r[2] for r in group], key=lambda s: hash_text(row_id + ':' + s))
        options = dict(zip('abcd', vals))
        field = dict(type='choice', instructions='Which numerical answer solves the problem?', criteria=options)
        label = next(k for k, v in options.items() if v == gold)
        added.append(dict(id=row_id, state=question, group=hash_text(question), stratum='numeric_choice',
                          source='gsm8k', source_id=str(idx), questions={'q':field}, expected={'q':label}))
assert len({r['id'] for r in core + added}) == len(core) + len(added)
measure_path = here / 'medir.py'
measure_env = {'__file__': str(measure_path)}
exec(compile(measure_path.read_text().split('candidate=d/')[0], str(measure_path), 'exec'), measure_env)
lengths = [measure_env['measure'](r) for r in added]
assert max(max(pair) for pair in lengths) <= 4096
mix = sorted(chain(core, added), key=lambda r: hash_text('mix-order-c1-' + r['id']))
dest = stage / 'decisoes-c1.jsonl.gz'
with dest.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', filename='', mtime=0) as out:
    for r in mix:
        out.write((packed(r) + '\n').encode())
totals = [sum(length[i] for length in lengths) for i in range(2)]
m = json.loads((stage / 'medicao.json').read_text())
native = [sum(x[arm]['total'] for x in m['native'].values()) + t for arm, t in zip(('2B','4B'),totals)]
manifest = dict(source='openai/gsm8k', revision=revision, split='main/train', license='MIT',
                train_parquet_sha256=hashlib.sha256((gsm/'train.parquet').read_bytes()).hexdigest(),
                native_tokens_added=dict(zip(('R03','R07'), totals)), native_tokens_total=dict(zip(('R03','R07'), native)),
                numeric_rows_drawn=len(pool), screen_counts=counts, matched_candidates={k:len(v) for k,v in hits.items()},
                rejected_unique=len(blocked), selected=len(added), mix_source_rows=Counter(r['source'] for r in mix),
                official_gold_verified=True, final_rows=len(mix), gzip_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
(stage / 'mistura-c1.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps(manifest, indent=2))
