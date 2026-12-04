"""MusicGen decoder LoRA and correctly shifted delayed-codebook SFT targets.

Audio codec steps are not musical events. This module implements SFT only.
"""
import math
import torch
from torch import nn


def delay_targets(codes, seed_frames, special_token):
    """codes [B,K,T] -> decoder inputs [B*K,T+K-1], labels [B,T+K-1,K].

    MusicGen's mono codebook k is delayed by k positions after BOS. Inputs are
    constructed before masking losses, so masking the seed never erases it.
    """
    if codes.ndim!=3 or not 0 < seed_frames < codes.shape[-1]:
        raise ValueError('Expected [B,K,T] codes and a nonempty seed and continuation')
    if codes.dtype!=torch.long or (codes<0).any() or (codes>=special_token).any():
        raise ValueError('Codec IDs must be long integers below the special token')
    batch,books,frames=codes.shape
    delayed=codes.new_full((batch,books,frames+books),special_token)
    for book in range(books):
        delayed[:,book,book+1:book+1+frames]=codes[:,book]
    decoder_inputs=delayed[...,:-1].reshape(batch*books,-1)
    labels=delayed[...,1:].clone()
    positions=torch.arange(labels.shape[-1],device=codes.device)
    for book in range(books):
        frame=positions-book
        labels[:,book,(frame<seed_frames)|(frame>=frames)]=-100
    return decoder_inputs,labels.transpose(1,2).contiguous()


class LoRALinear(nn.Module):
    def __init__(self,base,rank=8,alpha=16,dropout=.05):
        super().__init__()
        if not isinstance(base,nn.Linear) or rank<1:raise ValueError('Linear base and positive rank required')
        self.base=base;self.rank=rank;self.scale=alpha/rank
        self.adapter_scale=1.
        self.dropout=nn.Dropout(dropout)
        self.lora_A=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=torch.float32))
        self.lora_B=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A,a=math.sqrt(5))
        for parameter in self.base.parameters():parameter.requires_grad_(False)

    @property
    def weight(self):return self.base.weight

    @property
    def bias(self):return self.base.bias

    def forward(self,x):
        output=self.base(x)
        if self.adapter_scale==0:return output
        delta=nn.functional.linear(nn.functional.linear(self.dropout(x).to(self.lora_A.dtype),self.lora_A),self.lora_B)
        return output+delta.to(output.dtype)*self.scale*self.adapter_scale


def attach_lora(decoder,rank=8,alpha=16,dropout=.05):
    """Targets actual Transformers MusicGen modules, not AudioCraft's fused QKV."""
    for parameter in decoder.parameters():parameter.requires_grad_(False)
    names=[name for name,module in decoder.named_modules()
           if isinstance(module,nn.Linear) and name.rsplit('.',1)[-1] in
           {'q_proj','v_proj','out_proj','fc1','fc2'}]
    if not names:raise ValueError('No expected MusicGen decoder Linear modules found')
    for name in names:
        parent_name,_,attribute=name.rpartition('.')
        parent=decoder.get_submodule(parent_name) if parent_name else decoder
        setattr(parent,attribute,LoRALinear(getattr(parent,attribute),rank,alpha,dropout))
    return names


def disable_backbone_dropout(decoder):
    """Disable frozen-backbone stochastic corruption before attaching LoRA.

    Keep decoder.train() for gradient checkpointing. Newly attached adapter
    dropout remains independently configurable and is not touched here.
    """
    if any(isinstance(module,LoRALinear) for module in decoder.modules()):
        raise ValueError('Disable backbone dropout before attaching adapters')
    changed={}
    for name,module in decoder.named_modules():
        if isinstance(module,nn.Dropout):
            changed[name+'.p']=module.p;module.p=0.
        for attribute in ('dropout','attention_dropout','activation_dropout','layerdrop'):
            value=getattr(module,attribute,None)
            if isinstance(value,(float,int)) and not isinstance(value,bool):
                changed[name+'.'+attribute]=value;setattr(module,attribute,0.)
    return changed


def adapter_state(decoder):
    return {name:parameter.detach().float().cpu() for name,parameter in decoder.named_parameters()
            if name.endswith('lora_A') or name.endswith('lora_B')}
