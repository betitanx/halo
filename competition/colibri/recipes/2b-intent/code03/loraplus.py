"""Set LoRA factor learning rates before Halo constructs its scheduler."""
def split_lora_groups(optimizer, named_parameters, ratio=4):
    factors = {}
    for name, param in named_parameters:
        if param.requires_grad:
            side = "A" if ".lora_A." in name else "B" if ".lora_B." in name else None
            if side is None:
                raise ValueError(f"Unexpected trainable tensor in LoRA+ arm: {name}")
            factors[id(param)] = side
    ordered = [id(p) for group in optimizer.param_groups for p in group["params"]]
    if set(factors.values()) != {"A", "B"} or set(ordered) != set(factors) or len(ordered) != len(factors):
        raise ValueError("Optimizer and trainable adapter tensors differ")
    for group in list(optimizer.param_groups):
        params = group["params"]
        a = [i for i,p in enumerate(params) if factors[id(p)] == "A"]
        b = [i for i,p in enumerate(params) if factors[id(p)] == "B"]
        if not a:
            continue
        extra = dict(group)
        if "param_names" in group:
            labels = group["param_names"]
            group["param_names"] = [labels[i] for i in a]
            extra["param_names"] = [labels[i] for i in b]
        group["params"] = [params[i] for i in a]
        group["lr"] /= ratio
        if "initial_lr" in group:
            group["initial_lr"] /= ratio
        if b:
            optimizer.add_param_group({**extra, "params":[params[i] for i in b]})
