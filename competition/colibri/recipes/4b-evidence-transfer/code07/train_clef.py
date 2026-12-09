"""Train one Colibri-4B arm using the fixed GPU count and the Nadia/Clef contract."""

import argparse
import json
import os
import shutil
import tempfile
import time
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

import joint_schema_model as clef
import torch
import torch.distributed as dist
from clef_epoch import train_pass
from clef_epoch_state import Checkpoints, capture_rng, file_hash, trainables
from clef_training import arrange_loraplus, make_decider
from clef_window import EpochReader, train_window
from peft import PeftModel, get_peft_model_state_dict
from schema_residual import configure_head
import math
from safetensors.torch import load_file, save_file
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoModelForImageTextToText, set_seed

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.runtime.collectives import gather_on_rank0

MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
QUALIFIED_PARQUET = "ee6962c8cf5e446fecb92af4a2d4400a740f8d05e5d3941a8b28b42aa3e424b2"
SCHEDULE = 13879
HERE = Path(__file__).resolve().parent


def put_json(path, obj):
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")


def export_weights(net, remote, config, run):
    """Publish the adapter and architecture-specific head before marking the epoch complete."""
    folder = remote / "final"
    folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        local = Path(scratch)
        net.language_model.save_pretrained(local, save_embedding_layers=False)
        conf = json.loads((local / "adapter_config.json").read_text())
        conf.update(base_model_name_or_path=MODEL, revision=REVISION)
        put_json(local / "adapter_config.json", conf)
        head = {name: value.detach().cpu().contiguous() for name, value in net.head.state_dict().items()}
        save_file(head, str(local / "joint_head.safetensors"))
        put_json(local / "joint_head_config.json", config)
        put_json(local / "colibri_config.json", {"decision_head": run, "base": MODEL, "revision": REVISION})
        adapter = get_peft_model_state_dict(net.language_model, save_embedding_layers=False)
        for name, expected in (("adapter_model.safetensors", adapter), ("joint_head.safetensors", head)):
            actual = load_file(str(local / name))
            if actual.keys() != expected.keys() or any(
                v.dtype != expected[k].dtype or not torch.equal(v, expected[k].detach().cpu())
                for k, v in actual.items()
            ):
                raise ValueError(f"Export mismatch in {name}")
        hashes = {}
        for name in (
            "adapter_model.safetensors",
            "joint_head.safetensors",
            "adapter_config.json",
            "joint_head_config.json",
            "colibri_config.json",
        ):
            source = local / name
            hashes[name] = file_hash(source)
            shutil.copyfile(source, folder / name)
            if file_hash(folder / name) != hashes[name]:
                raise ValueError(f"Bucket readback failed for {name}")
    return {"adapter": hashes["adapter_model.safetensors"], "head": hashes["joint_head.safetensors"]}


def replica_state(model, opt, world):
    """Verify every trainable and named optimizer tensor across the two devices."""
    digest = sha256()
    for name, param in trainables(model).items():
        digest.update(name.encode())
        for key, value in [("weight", param), *sorted(opt.state.get(param, {}).items())]:
            digest.update(key.encode())
            if isinstance(value, torch.Tensor):
                raw = value.detach().reshape(-1).contiguous().view(torch.uint8).cpu()
                digest.update(raw.numpy().tobytes())
            else:
                digest.update(repr(value).encode())
    local = digest.hexdigest()
    if world > 1:
        copies = [None] * world
        dist.all_gather_object(copies, local)
        if len(set(copies)) != 1:
            raise ValueError("Trainables or optimizer differ between GPU replicas")
    return local


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "epoch", "parquet", "config", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--run", required=True, choices=("standard", "bilinear"))
    parser.add_argument("--qualification", action="store_true")
    parser.add_argument("--max-updates", type=int)
    args = parser.parse_args()
    epoch = json.loads(args.epoch.read_text())
    if epoch["revision"] != REVISION or file_hash(args.parquet) != epoch["encoded_file_sha256"]:
        raise ValueError("Wrong Qwen revision or encoded corpus")
    if args.qualification or args.run!='bilinear' or epoch['pool_sha256']!=os.environ['POOL_SHA'] or epoch['scope']!='continuation':
        raise ValueError('Unexpected continuation pool')
    for name,h in epoch['parent_files'].items():
        if file_hash(args.config/name)!=h:raise ValueError('Wrong parent component '+name)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    expected = 1 if args.run == "standard" else 2
    if world != expected or torch.cuda.device_count() != expected or not 0 <= rank < world:
        raise RuntimeError(f"{args.run} requires exactly {expected} RTX PRO 6000 GPUs")
    print("COLIBRI_DEVICE", rank, world, torch.cuda.get_device_name(rank), torch.cuda.get_device_capability(rank), flush=True)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if (
        torch.cuda.get_device_capability(device) != (12, 0)
        or "RTX PRO 6000" not in torch.cuda.get_device_name(device).upper()
    ):
        raise RuntimeError("Unexpected GPU for the official recipe")
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    set_seed(3407)
    torch.backends.cuda.enable_cudnn_sdp(False)
    cfg = json.loads((args.config / "joint_head_config.json").read_text())
    adapter = json.loads((args.config / "adapter_config.json").read_text())
    base = AutoModelForImageTextToText.from_pretrained(
        args.base, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": device}
    )
    base.config.use_cache=False
    language=PeftModel.from_pretrained(base,str(args.config),is_trainable=True,local_files_only=True,autocast_adapter_dtype=False)
    expected_weights=load_file(str(args.config/'adapter_model.safetensors'))
    actual=get_peft_model_state_dict(language,save_embedding_layers=False)
    assert set(actual)==set(expected_weights) and all(torch.equal(v.cpu(),expected_weights[k]) for k,v in actual.items())
    head=clef.JointSchemaHead(**cfg)
    configure_head(head,'bilinear')
    head.load_state_dict(load_file(str(args.config/'joint_head.safetensors')),strict=True)
    model=clef.ClefModel(language,head.to(device)).train()
    named = trainables(model)
    if sum(p.numel() for p in named.values()) != (62520836 if args.run == "standard" else 62782980):
        raise ValueError("Unexpected trainable dimensions")
    groups = []
    for decay in (True, False):
        members = {n: p for n, p in named.items() if (p.ndim >= 2) == decay}
        if members:
            groups.append(
                {
                    "params": list(members.values()),
                    "param_names": list(members),
                    "weight_decay": 0.01 if decay else 0.0,
                }
            )
    opt = AdamWBF16(groups, lr=5e-5)
    arrange_loraplus(opt, model)
    peaks = [g["lr"]*0.25 for g in opt.param_groups]
    sources = [
        HERE / (name + ".py")
        for name in (
            "train_clef",
            "clef_epoch",
            "clef_epoch_state",
            "clef_window",
            "clef_training",
            "clef_batches",
            "schema_residual",
        )
    ]
    sources += [args.config / "adapter_config.json", args.config / "joint_head_config.json", Path(clef.__file__)]
    recipe = sha256("".join(file_hash(p) for p in sources).encode()).hexdigest()
    identity = {
        "run": args.run,
        "base_revision": REVISION,
        "encoded": epoch["encoded_file_sha256"],
        "recipe": recipe,
        "pool_sha256": epoch["pool_sha256"],
        "seed": 3407,
        "world_size": world,
        "scope": epoch["label"],
    }
    store = Checkpoints(args.out, identity)
    cursor = store.restore(model, opt, device, rank)
    start_digest = replica_state(model, opt, world)
    if world > 1:
        positions = [None] * world
        dist.all_gather_object(positions, (store.step, store.slot))
        if len(set(positions)) != 1:
            raise ValueError("Replica checkpoint cursors differ")
        parallel = DistributedDataParallel(
            model,
            device_ids=[rank],
            output_device=rank,
            init_sync=False,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
    else:
        parallel = model
    restored_step = cursor["step"] if cursor else 0
    reader = EpochReader(args.parquet)

    hist=[];samples=[]
    if cursor and (args.out/'live.json').exists():
        previous=json.loads((args.out/'live.json').read_bytes())
        hist=[r for r in previous['trace'] if r[0]<=restored_step]
        samples=[r for r in previous['samples'] if r[0]<=restored_step]
    seen=cursor['rows'] if cursor else 0
    tokens=cursor['native_tokens'] if cursor else 0
    step=restored_step;interval=[];norms=[]
    def live(complete=False):
        if rank==0:
            put_json(args.out/'live.json',dict(label=epoch['label'],time=time.time(),complete=complete,step=step,
                rows=seen,total_rows=epoch['rows'],total_steps=math.ceil(epoch['rows']/64),native_tokens=tokens,
                pool_sha256=epoch['pool_sha256'],trace=hist,samples=samples,recipe='LoRA+ 4:1',metrics=last_metrics))
    last_metrics={};live()
    def step_window(rows, factor):
        nonlocal step,seen,tokens,last_metrics
        for g, peak in zip(opt.param_groups, peaks, strict=True):
            g["lr"] = peak * factor
        opt.zero_grad(set_to_none=True)
        loss, _ = train_window(
            parallel,
            rows,
            clef,
            0,
            device,
            rank,
            world,
            lambda v: v.backward(),
            no_sync=parallel.no_sync if world > 1 else nullcontext,
            autocast=lambda: torch.autocast("cuda", dtype=torch.bfloat16),
        )
        grad=torch.nn.utils.clip_grad_norm_(list(named.values()), 1.0, foreach=True, error_if_nonfinite=True)
        opt.step()
        if world > 1:
            dist.all_reduce(loss)
        current=loss.item()/len(rows)
        if not math.isfinite(current):raise ValueError('Nonfinite loss')
        step+=1;seen+=len(rows);tokens+=sum(len(r['input_ids']) for r in rows)
        interval.append((current,len(rows)));norms.append(grad.item())
        if step==1 or step%32==0 or seen==epoch['rows']:
            mean=sum(v*n for v,n in interval)/sum(n for v,n in interval)
            hist.append([step,mean]);samples.append([step,time.time(),tokens])
            last_metrics=dict(loss=current,mean_loss=mean,grad_norm=norms[-1],max_grad_norm_before_clip=max(norms),clipped_updates=sum(v>1 for v in norms),window=len(norms),lr_factor=factor)
            live();interval.clear();norms.clear()
            if rank==0:print('COLIBRI_TRAIN',step,seen,current,flush=True)
        return current

    def progress(cur, **extra):
        put_json(
            args.out / "progress.json",
            {
                **identity,
                **cur,
                "job": os.environ["COLIBRI_JOB_ID"],
                "restored_step": restored_step,
                "initial_state_sha256": start_digest,
                "complete": False,
                **extra,
            },
        )

    def checkpoint(cur):
        rank_rng = gather_on_rank0(capture_rng(device)) if world > 1 else None
        digest = replica_state(model, opt, world) if args.qualification else None
        if rank == 0:
            receipt = store.save(model, opt, device, cur, rank_rng)
            progress(cur, state_sha256=receipt["sha256"], replica_state_sha256=digest)
        if world > 1:
            dist.barrier()

    def checkpoint_due(deadline):
        flag = torch.tensor(int(rank == 0 and time.monotonic() >= deadline), device=device)
        dist.broadcast(flag, src=0)
        return bool(flag.item())

    current = train_pass(
        reader,
        epoch,
        cursor,
        step_window,
        checkpoint,
        max_updates=args.max_updates,
        warmup=math.ceil(0.05*math.ceil(epoch["rows"]/64)),
        schedule_updates=math.ceil(epoch["rows"]/64),
        checkpoint_due=checkpoint_due if world > 1 else None,
    )
    if current["rows"] < epoch["rows"] and rank == 0:
        pilot_dir = args.out / "pilot"
        pilot_dir.mkdir(exist_ok=True)
        weights = export_weights(model, pilot_dir, cfg, args.run)
        progress(current, weights=weights, complete=False)
    if current["rows"] == epoch["rows"]:
        final_digest = replica_state(model, opt, world)
        if rank == 0:
            weights = export_weights(model, args.out, cfg, args.run)
            progress(current, weights=weights, complete=True, replica_state_sha256=final_digest)
            live(complete=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
