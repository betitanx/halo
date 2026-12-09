"""One complete, ordered pass over the frozen Colibri training corpus with Halo."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from datasets import Dataset
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.sft import DistributedSFTTrainer
from safetensors import safe_open
from transformers import TrainerCallback, set_seed
from trl import SFTConfig

from model import load_decider
from loraplus import split_lora_groups


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(2**22), b""):
            h.update(block)
        return h.hexdigest()


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def collate(rows, pad):
    width = max(len(r["input_ids"]) for r in rows)
    choices = max(len(r["candidate_token_ids"]) for r in rows)
    tokens = torch.full((len(rows), width), pad, dtype=torch.long)
    mask = torch.zeros_like(tokens)
    ids = torch.zeros((len(rows), choices), dtype=torch.long)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    for i, r in enumerate(rows):
        size = len(r["input_ids"])
        n = len(r["candidate_token_ids"])
        tokens[i, -size:] = torch.tensor(r["input_ids"])
        mask[i, -size:] = 1
        ids[i, :n] = torch.tensor(r["candidate_token_ids"])
        valid[i, :n] = True
    result = {"input_ids": tokens, "attention_mask": mask, "choices": ids, "valid": valid,
            "gold": torch.tensor([r["gold_option"] for r in rows]), "positions": [r["row_index"] for r in rows]}
    if "penalty_bits" in rows[0]:
        result["incompatible"] = torch.tensor([[bool(r["penalty_bits"] & (1 << j)) for j in range(choices)] for r in rows])
    return result


class DecisionTrainer(DistributedSFTTrainer):
    RECORDS_LOSS_METRICS = False

    def _get_train_sampler(self, train_dataset=None):
        return torch.utils.data.SequentialSampler(self.train_dataset if train_dataset is None else train_dataset)

    def _get_num_items_in_batch(self, batch_samples, device):
        return sum(len(x["gold"]) for x in batch_samples)

    def create_optimizer(self, *args, **kwargs):
        opt = super().create_optimizer(*args, **kwargs)
        if getattr(self, "loraplus", False) and not self.loraplus_groups_set:
            split_lora_groups(opt, self.model.named_parameters())
            self.loraplus_groups_set = True
        if self.residual and not self.head_group_added:
            selected = {id(p) for n, p in self.model.named_parameters() if "colibri_head" in n and p.requires_grad}
            if len(selected) != 1:
                raise ValueError("Expected exactly one trainable residual weight")
            for group in list(opt.param_groups):
                head = [p for p in group["params"] if id(p) in selected]
                if head:
                    keep = [id(p) not in selected for p in group["params"]]
                    head_group = {**group, "params": head, "lr": 1e-4}
                    if "param_names" in group:
                        pairs = list(zip(group["param_names"], keep, strict=True))
                        head_group["param_names"] = [name for name, stays in pairs if not stays]
                        group["param_names"] = [name for name, stays in pairs if stays]
                    group["params"] = [p for p, stays in zip(group["params"], keep, strict=True) if stays]
                    opt.add_param_group(head_group)
                    break
            else:
                raise ValueError("Optimizer omitted the residual head")
            self.head_group_added = True
        return opt

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        pos = inputs["positions"]
        if self.cursor is None:
            self.cursor = self.state.global_step * 8
        if pos != list(range(self.cursor, self.cursor + len(pos))):
            raise RuntimeError(f"Unexpected training order at {self.cursor}: {pos}")
        self.cursor += len(pos)
        logits = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                       use_cache=False, logits_to_keep=1).logits[:, -1]
        scores = logits.gather(-1, inputs["choices"]).float().masked_fill(~inputs["valid"], -1e9)
        loss = F.cross_entropy(scores, inputs["gold"], reduction="sum")
        if self.brier:
            prob = F.softmax(scores, dim=-1)
            target = F.one_hot(inputs["gold"], num_classes=scores.shape[1])
            loss = loss + 0.1 * (prob - target).square().sum()
        if "incompatible" in inputs:
            loss = loss + 0.20 * F.softmax(scores, dim=-1).masked_select(inputs["incompatible"]).sum()
        loss = loss / num_items_in_batch
        return (loss, {"logits": scores}) if return_outputs else loss


class Live(TrainerCallback):
    def __init__(self,root,epoch,start):
        self.root=root;self.epoch=epoch;self.start=start;self.trace=[];self.samples=[];self.last=start
    def report(self,step,logs=None,done=False):
        n=min(step*8,self.epoch['rows'])
        data=dict(label='Colibri-2B',step=step,total_steps=math.ceil(self.epoch['rows']/8),rows=n,
                  native_tokens=self.native_prefix[n],total_rows=self.epoch['rows'],trace=self.trace,samples=self.samples,
                  time=time.time(),complete=done,pool_sha256=self.epoch['pool_sha256'],recipe='LoRA+ 4:1',metrics=logs or {})
        atomic_json(self.root/'live.json',data)
    def on_log(self,args,state,control,logs=None,**kwargs):
        if (logs or {}).get('loss') is not None:
            if not all(math.isfinite(float(logs[k])) for k in ('loss','grad_norm') if k in logs):raise ValueError('Nonfinite loss or gradient')
            step=state.global_step
            self.trace.append([step,logs['loss']]);self.samples.append([step,time.time(),self.native_prefix[min(step*8,self.epoch['rows'])]])
            self.report(step,{k:float(v) for k,v in logs.items() if k in ('loss','grad_norm','learning_rate')})
    def on_step_end(self,args,state,control,**kw):
        if state.global_step==1 or time.monotonic()-self.last>300 or state.global_step==state.max_steps:
            control.should_save=True;self.last=time.monotonic()
        if time.monotonic()-self.start>=int(os.environ['TRAIN_SECONDS']):
            control.should_save=control.should_training_stop=True

def main():
    import pyarrow.compute as pc
    from safetensors.torch import load_file
    from peft import get_peft_model_state_dict
    start=time.monotonic();root=Path(os.environ['STATE']);root.mkdir(parents=True,exist_ok=True)
    base=Path(os.environ['INPUT']); data_stem=os.environ.get('COLIBRI_INPUT_STEM', 'train')
    epoch=json.loads((base/(data_stem+'.json')).read_text())
    assert epoch['pool_sha256']==os.environ['POOL_SHA'] and digest(base/(data_stem+'.parquet'))==epoch['encoded_file_sha256']
    for name,h in epoch['parent_files'].items():assert digest(base/'parent'/name)==h
    torch.cuda.set_device(0);assert 'RTX PRO 6000' in torch.cuda.get_device_name(0) and torch.cuda.device_count()==1
    dist.init_process_group('nccl',device_id=torch.device('cuda',0));set_seed(3407);torch.backends.cuda.enable_cudnn_sdp(False)
    tok,model=load_decider(adapter=base/'parent')
    expected=load_file(str(base/'parent/adapter_model.safetensors'));actual=get_peft_model_state_dict(model,save_embedding_layers=False)
    assert set(expected)==set(actual) and all(torch.equal(v.to(expected[k].dtype).cpu(),expected[k]) for k,v in actual.items())
    table=pq.read_table(base/(data_stem+'.parquet')); assert len(table)==epoch['rows']
    digest_ids=sha256()
    for rid in table['id'].to_pylist():digest_ids.update((rid+'\n').encode())
    assert digest_ids.hexdigest()==epoch['ordered_ids_sha256'] and sum(k>=26 for k in table['gold_option'].to_pylist())==epoch['long_gold_rows']
    cb=Live(root,epoch,start);cb.native_prefix=np.r_[0,np.cumsum(pc.list_value_length(table['input_ids']).to_numpy())].tolist()
    assert cb.native_prefix[-1]==epoch['native_input_tokens']
    steps=math.ceil(len(table)/8)
    cfg=SFTConfig(output_dir=str(root),bf16=True,per_device_train_batch_size=2,gradient_accumulation_steps=4,learning_rate=1.25e-5,
        warmup_steps=math.ceil(.04*steps),lr_scheduler_type='cosine',max_steps=steps,max_grad_norm=1.0,gradient_checkpointing=False,
        save_strategy='steps',save_steps=steps,save_total_limit=2,logging_strategy='steps',logging_steps=25,logging_first_step=True,
        report_to='none',remove_unused_columns=False,dataloader_num_workers=0,dataloader_drop_last=False,disable_tqdm=True,
        optim='adamw_torch_fused',seed=3407,data_seed=3407,packing=False,loss_type='nll',dataset_kwargs={'skip_prepare_dataset':True})
    trainer=DecisionTrainer(model=model,args=cfg,processing_class=tok,parallelism_config=ParallelismConfig(),
        train_dataset=Dataset(table.drop(['id'])),data_collator=lambda rows:collate(rows,tok.pad_token_id),callbacks=[cb])
    trainer.residual=trainer.brier=trainer.head_group_added=trainer.loraplus_groups_set=False
    trainer.loraplus=True;trainer.cursor=None;trainer.model_accepts_loss_kwargs=True;trainer.loss_is_scaled_for_ga=True
    last=max((int(x.parent.name.split('-')[1]) for x in root.glob('checkpoint-*/trainer_state.json') if (x.parent/'optimizer.pt').is_file() and (x.parent/'rng_state.pth').is_file()),default=0)
    if last and (root/'live.json').exists():
        history=json.loads((root/'live.json').read_text())
        assert history['pool_sha256']==epoch['pool_sha256']
        cb.trace=[x for x in history['trace'] if x[0]<=last];cb.samples=[x for x in history['samples'] if x[0]<=last]
    cb.report(last);trainer.train(resume_from_checkpoint=str(root/f'checkpoint-{last}') if last else None)
    if trainer.state.global_step==steps:
        assert trainer.cursor==len(table);trainer.save_model(str(root/'final'));cb.report(steps,done=True)
    dist.destroy_process_group()

if __name__=='__main__':main()
