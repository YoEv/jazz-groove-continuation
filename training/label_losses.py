"""Continuation-only weighted CE and frozen-original reference KL (SFT, not RL)."""
import torch
import torch.nn.functional as F


def continuation_cross_entropy(logits,labels,frame_weights,*,per_example=False):
    batch,length,books=labels.shape
    target=labels.transpose(1,2).reshape(batch*books,length)
    valid=target!=-100
    weights=torch.ones_like(target,dtype=torch.float32)
    for book in range(books):
        for example in range(batch):weights[example*books+book,250+book:750+book]=frame_weights[example]
    ce=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),target.reshape(-1),reduction='none',ignore_index=-100).reshape_as(target)
    weighted_valid = weights * valid
    if per_example:
        weighted = ((ce * weighted_valid).reshape(batch, -1).sum(1) /
                    weighted_valid.reshape(batch, -1).sum(1)).mean()
    else:
        weighted = (ce * weighted_valid).sum() / weighted_valid.sum()
    unweighted=ce[valid].mean()
    return weighted,unweighted,valid


def label_weighted_loss(logits,reference_logits,labels,frame_weights,*,per_example=False):
    weighted,unweighted,valid=continuation_cross_entropy(logits,labels,frame_weights,per_example=per_example)
    with torch.no_grad():reference_logp=F.log_softmax(reference_logits.float(),dim=-1)
    policy_logp=F.log_softmax(logits.float(),dim=-1)
    divergence=(reference_logp.exp()*(reference_logp-policy_logp)).sum(-1)
    kl=divergence[valid].mean().clamp_min(0.)
    return weighted,unweighted,kl
