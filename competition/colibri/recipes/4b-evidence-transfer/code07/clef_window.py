"""Read a global update from the encoded corpus and normalize variable-size rank microbatches."""
from bisect import bisect_right
from contextlib import nullcontext
from math import isfinite
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from clef_batches import plan_update

class EpochReader:
    def __init__(self,path):
        self.file=pq.ParquetFile(path)
        self.offsets=[0]
        for i in range(self.file.num_row_groups):
            self.offsets.append(self.offsets[-1]+self.file.metadata.row_group(i).num_rows)
        self.cached_group=None
        self.table=None
    def read(self,start,stop):
        if not 0<=start<stop<=self.offsets[-1]:raise IndexError((start,stop))
        rows=[]
        while start<stop:
            group=bisect_right(self.offsets,start)-1
            end=min(stop,self.offsets[group+1])
            if group!=self.cached_group:
                self.table=self.file.read_row_group(group)
                self.cached_group=group
            rows.extend(self.table.slice(start-self.offsets[group],end-start).to_pylist())
            start=end
        return rows

def target_losses(logits, targets, rows):
    """Use empirical votes when present. Keep the original single-label path for other rows."""
    if all(row.get("target_probs") is None for row in rows):
        return F.cross_entropy(logits, targets, reduction="none")
    target_rows = []
    for row in rows:
        n = len(row["option_ids"])
        votes = row.get("target_probs")
        if votes is None:
            votes = [0.0] * n
            votes[row["gold_option"]] = 1.0
        if len(votes) != n or any(not isfinite(v) or v < 0 for v in votes):
            raise ValueError(f"Invalid target probabilities for {row['id']}")
        if abs(sum(votes) - 1) > 1e-6:
            raise ValueError(f"Invalid target probability mass for {row['id']}")
        target_rows.append([*votes, *([0.0] * (logits.shape[-1] - n))])
    probs = logits.new_tensor(target_rows)
    # Padded logits yield -inf. Ignore those and other zero-mass entries before multiplying.
    logp = logits.log_softmax(dim=-1).masked_fill(probs == 0, 0)
    return -(probs * logp).sum(dim=-1)


def train_window(model,rows,clef,pad_id,device,rank,world_size,backward,no_sync=nullcontext,autocast=nullcontext):
    """With mean DDP gradients, each decision contributes 1/global_rows, including the last update."""
    real_count=len(rows)
    if world_size==2 and real_count%2:rows=[*rows,rows[-1]]
    rounds=plan_update([len(r['input_ids']) for r in rows],0,world_size)
    loss_sum=torch.zeros((),dtype=torch.float32,device=device)
    for i,parts in enumerate(rounds):
        part=parts[rank];local=rows[part.start:part.stop]
        records=[];golds=[]
        for row in local:
            kind = row['question_type']
            if type(kind) is not int or kind not in clef.QUESTION_TYPES.values():
                raise ValueError(f'Invalid question_type {kind!r}')
            q=clef.EncodedQuestion('decisao',kind,tuple(row['question_span']),tuple(map(tuple,row['option_spans'])),tuple(row['option_ids']))
            records.append(clef.EncodedRecord(tuple(row['input_ids']),(q,),row['id']))
            golds.append(row['gold_option'])
        batch=clef.collate_records(records,pad_id,device)
        with (no_sync() if i+1<len(rounds) else nullcontext()),autocast():
            output=model(batch)
            logits=torch.nn.utils.rnn.pad_sequence([one[0].float() for one in output],batch_first=True,padding_value=-torch.inf)
            targets=torch.tensor(golds,device=device,dtype=torch.long)
            effective=max(0,min(part.stop,real_count)-part.start)
            subtotal=target_losses(logits,targets,local)[:effective].sum()
            backward(subtotal*(world_size/real_count))
            loss_sum+=subtotal.detach()
    return loss_sum,len(rounds)
