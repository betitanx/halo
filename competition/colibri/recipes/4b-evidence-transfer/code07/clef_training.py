"""Build the two Nadia-style training arms from a pristine Qwen3.5-4B backbone."""
from peft import LoraConfig,get_peft_model
from schema_residual import configure_head

def make_decider(backbone, adapter_config, head_config, run, clef):
    if run not in ('standard','bilinear'):
        raise ValueError("Unexpected arm")
    backbone.config.use_cache=False
    lora=LoraConfig(r=adapter_config['r'],lora_alpha=adapter_config['lora_alpha'],
        lora_dropout=adapter_config['lora_dropout'],bias=adapter_config['bias'],
        target_modules=adapter_config['target_modules'],task_type='CAUSAL_LM',
        use_rslora=adapter_config['use_rslora'],use_dora=adapter_config['use_dora'])
    language=get_peft_model(backbone,lora,autocast_adapter_dtype=False)
    head=clef.JointSchemaHead(**head_config)
    configure_head(head,run)
    return clef.ClefModel(language, head)

def arrange_loraplus(optimizer,model):
    """Split Halo's decay groups by role, retaining original names and weight decay."""
    by_id={}
    rates={'A':1.25e-5,'B':5e-5,'head':1e-4}
    for name,param in model.named_parameters():
        if not param.requires_grad:continue
        if '.lora_A.' in name:role='A'
        elif '.lora_B.' in name:role='B'
        elif name.startswith('head.'):role='head'
        else:raise ValueError(f'Unexpected trainable parameter: {name}')
        by_id[id(param)]=role
    ids=[id(p) for g in optimizer.param_groups for p in g['params']]
    if set(ids)!=set(by_id) or len(set(ids))!=len(ids) or set(by_id.values())!=set(rates):
        raise ValueError("Trainable tensors and optimizer groups disagree")
    for group in list(optimizer.param_groups):
        params=group['params']
        if not params:continue
        old=dict(group)
        labels=old.get('param_names')
        if labels is not None and len(labels)!=len(params):
            raise ValueError("Optimizer group names and parameters differ")
        first=True
        for role,lr in rates.items():
            indices=[i for i,p in enumerate(params) if by_id[id(p)]==role]
            if not indices:continue
            values={**old,'params':[params[i] for i in indices],'lr':lr}
            if labels is not None:values['param_names']=[labels[i] for i in indices]
            if 'initial_lr' in values:values['initial_lr']=lr
            if first:
                group.update(values)
                first=False
            else:optimizer.add_param_group(values)
