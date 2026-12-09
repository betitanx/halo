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


class SaveProgress(TrainerCallback):
    def __init__(self, root, steps, pool, deadline, start, arm):
        self.root, self.steps, self.pool, self.deadline = root, steps, pool, deadline
        self.start, self.last, self.arm = start, time.monotonic(), arm
        self.marks = {math.ceil(steps/3), math.ceil(2*steps/3), steps}
        self.previous_periodic = None
        self.slow_intervals = 0

    def on_step_end(self, args, state, control, **kwargs):
        now = time.monotonic()
        if now >= self.deadline:
            control.should_training_stop = True
        periodic = now-self.last >= 300
        if periodic:
            if self.previous_periodic is not None:
                old_step, old_time = self.previous_periodic
                seconds_per_step = (now - old_time) / (state.global_step - old_step)
                self.slow_intervals = self.slow_intervals + 1 if seconds_per_step > 0.43 else 0
                print("COLIBRI_SPEED", state.global_step, round(seconds_per_step, 4), flush=True)
                if self.slow_intervals >= 2 and self.steps - state.global_step > 3000:
                    control.should_training_stop = True
                    print("COLIBRI_RELOCATE_AFTER_CHECKPOINT", state.global_step, flush=True)
            self.previous_periodic = (state.global_step, now)
        if periodic or state.global_step in self.marks or control.should_training_stop or state.global_step in (32,64):
            control.should_save = True

    def on_save(self, args, state, control, **kwargs):
        step = state.global_step
        ckpt = self.root / f"checkpoint-{step}"
        required = ["adapter_model.safetensors", "adapter_config.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"]
        if not all((ckpt / name).is_file() and (ckpt / name).stat().st_size for name in required):
            raise RuntimeError(f"Incomplete checkpoint {step}")
        with safe_open(str(ckpt / required[0]), framework="pt") as f:
            heads = [k for k in f.keys() if "colibri_head" in k]
            if len(heads) != int(self.arm == "residual"):
                raise ValueError("Residual export mismatch")
            if heads and not torch.any(f.get_tensor(heads[0]) != 0):
                raise ValueError("Residual remained zero after training")
        progress = dict(step=step, rows=step*8, pool_sha256=self.pool, recipe=self.arm, adapter_sha256=digest(ckpt/required[0]))
        atomic_json(ckpt/"cursor.json", progress)
        if step in self.marks:
            mark = self.root / "milestones" / str(step)
            mark.mkdir(parents=True, exist_ok=True)
            for name in required[:2]:
                shutil.copyfile(ckpt/name, mark/name)
            atomic_json(mark/"cursor.json",progress)
        atomic_json(self.root/"progress.json", progress)
        self.last=time.monotonic()
        print("COLIBRI_CHECKPOINT", json.dumps(progress), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--arm",choices=["control","residual","lower-lr","brier","evidence"],required=True)
    p.add_argument("--seed",type=int,default=3407)
    p.add_argument("--seconds",type=int,required=True,help="remaining seconds authorized for this attempt")
    p.add_argument("--prefix-checkpoint", type=Path)
    args=p.parse_args()
    start=time.monotonic()
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", device_id=torch.device("cuda",0))
    set_seed(args.seed)
    torch.backends.cuda.enable_cudnn_sdp(False)
    root=args.output_dir
    root.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((args.input_dir/"manifest.json").read_text())
    path=args.input_dir/"pool.parquet"
    frozen_sha256="5ac7349240a4090cd6cafb3ae5a6ab54923539ced0bae02100130853174814e8"
    if digest(path)!=frozen_sha256 or manifest["sha256"]!=frozen_sha256 or manifest["rows"] != 888200 or manifest["reference_tokens"] != 222225241:
        raise ValueError("Frozen training corpus mismatch")
    table=pq.read_table(path,columns=["input_ids","candidate_token_ids","gold_option"],use_threads=False)
    if len(table)!=manifest["rows"]: raise ValueError("Data length mismatch")
    if args.arm=="evidence":
        mask=args.input_dir/"evidence.npy"
        if digest(mask)!="48662cacce7023a608930c819c61dcca7cd29b5613cb696a90866b83f1538de8":raise ValueError("Evidence mask revision")
        table=table.append_column("penalty_bits",pa.array(np.load(mask,allow_pickle=False)))
    ds=Dataset(table.append_column("row_index",pa.array(np.arange(len(table),dtype=np.int32))))
    tokenizer,model=load_decider(residual=args.arm=="residual")
    steps=manifest["updates"]
    cfg=SFTConfig(output_dir=str(root),bf16=True,per_device_train_batch_size=2,gradient_accumulation_steps=4,
                  learning_rate=2.5e-5 if args.arm=="lower-lr" else 5e-5,warmup_steps=manifest["warmup_steps"],
                  lr_scheduler_type="cosine",max_steps=steps,max_grad_norm=1.0,gradient_checkpointing=False,
                  save_strategy="steps",save_steps=steps,save_total_limit=3,logging_strategy="steps",logging_steps=250,
                  report_to="none",remove_unused_columns=False,dataloader_num_workers=0,dataloader_drop_last=False,
                  disable_tqdm=True, optim="adamw_torch_fused",seed=args.seed,data_seed=3407,packing=False,
                  loss_type="nll",dataset_kwargs={"skip_prepare_dataset":True})
    cb=SaveProgress(root,steps,manifest["sha256"],start+args.seconds,start,args.arm)
    trainer=DecisionTrainer(model=model,args=cfg,processing_class=tokenizer,parallelism_config=ParallelismConfig(),
                            train_dataset=ds,data_collator=lambda rows:collate(rows,tokenizer.pad_token_id),callbacks=[cb])
    trainer.residual=args.arm=="residual"
    trainer.brier=args.arm=="brier"
    trainer.head_group_added=False
    trainer.cursor=None
    trainer.model_accepts_loss_kwargs=True
    trainer.loss_is_scaled_for_ga=True
    candidates=[]
    for stamp in root.glob("checkpoint-*/cursor.json"):
        cursor=json.loads(stamp.read_text())
        if cursor["pool_sha256"]!=manifest["sha256"] or cursor["recipe"]!=args.arm: raise ValueError("Cannot mix training states")
        candidates.append((cursor["step"],str(stamp.parent)))
    last=max(candidates,default=(0,None))
    if last[1] is not None:
        verified=Path(last[1])
        stamp=json.loads((verified/"cursor.json").read_text())
        if (stamp["rows"]!=8*last[0] or digest(verified/"adapter_model.safetensors")!=stamp["adapter_sha256"]
                or json.loads((verified/"trainer_state.json").read_text())["global_step"]!=last[0]):
            raise ValueError("Stored model or resume cursor changed")
        for name in ("optimizer.pt","scheduler.pt","rng_state.pth"):
            if not (verified/name).stat().st_size:raise ValueError(f"Missing resume state {name}")
    if last[1] is None and args.prefix_checkpoint:
        ckpt=args.prefix_checkpoint
        cur=json.loads((ckpt/"cursor.json").read_text())
        historical = args.input_dir.parent/"data"/"pool.parquet"
        if (cur["pool_sha256"]!="641cd7d6a51c5505beacd2644b041c0a529bce0a102a63b9d0e0dc4c60d40968"
                or (cur["step"],cur["rows"],cur["recipe"],args.seed)!=(32,256,args.arm,3407)
                or digest(historical)!=cur["pool_sha256"] or digest(ckpt/"adapter_model.safetensors")!=cur["adapter_sha256"]):
            raise ValueError("Historical checkpoint identity mismatch")
        old=pq.ParquetFile(historical).read_row_group(0).slice(0,256)
        new=pq.ParquetFile(path).read_row_group(0).slice(0,256)
        if not old.equals(new,check_metadata=False):raise ValueError("Every consumed field must match")
        for name in ["optimizer.pt","scheduler.pt","rng_state.pth","trainer_state.json"]:
            if not (ckpt/name).stat().st_size:raise ValueError(name)
        if json.loads((ckpt/"trainer_state.json").read_text())["global_step"]!=32:raise ValueError("Cursor mismatch")
        last=(32,str(ckpt))
        print("COLIBRI_PREFIX_VERIFIED",cur["adapter_sha256"],"identical_rows",256,flush=True)
    if last[0] < steps:
        print("COLIBRI_START",args.arm,"rows",len(ds),"resume",last[0],"node",os.getenv("MODAL_TASK_ID"),flush=True)
        trainer.train(resume_from_checkpoint=last[1])
        if trainer.state.global_step!=steps or trainer.cursor!=len(ds):
            raise RuntimeError(f"Passage paused at the cost ceiling; last step {trainer.state.global_step}")
    final=json.loads((root/"progress.json").read_text())
    if final["rows"] != len(ds) or final["step"] != steps: raise ValueError("Final checkpoint incomplete")
    atomic_json(root/"completed.json",final)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
