"""Mono delayed-codebook, full-support fixed-horizon sampling and logp replay.

This is an audio-policy primitive, not an event judge or RL trainer. The
forward callback must return raw logits and cache at CFG=1, temperature=1,
with all dropout disabled. No logits warping or early stopping is supported.
"""
import torch
from training.musicgen_adapter import delay_targets


@torch.no_grad()
def sample_codes(forward,seed,frames,special_token,generator=None):
    if seed.ndim!=3 or seed.dtype!=torch.long or min(seed.shape)<1 or not isinstance(frames,int) or isinstance(frames,bool) or frames<1:
        raise ValueError('Nonempty long [batch, mono codebooks, seed frames] required')
    if not isinstance(special_token,int) or isinstance(special_token,bool) or special_token<2 or bool(((seed<0)|(seed>=special_token)).any()):
        raise ValueError('Seed must contain codec IDs, not padding')
    batch,books,seed_frames=seed.shape;total=seed_frames+frames;length=total+books-1
    delayed=seed.new_full((batch,books,total+books),special_token)
    for book in range(books):delayed[:,book,book+1:book+1+seed_frames]=seed[:,book]
    indices=torch.arange(length,device=seed.device)[None,:]-torch.arange(books,device=seed.device)[:,None]
    valid=((indices>=seed_frames)&(indices<total))[None].expand(batch,-1,-1)
    flat=delayed.reshape(batch*books,-1);mask=valid.reshape(batch*books,length)
    logp=torch.zeros((batch*books,length),device=seed.device,dtype=torch.float32)
    inputs=flat[:,:seed_frames+1];past=None
    for position in range(seed_frames,length):
        result=forward(inputs,past,True)
        logits=result.logits[:,-1].float();past=result.past_key_values
        if logits.shape!=(batch*books,special_token) or past is None or not bool(torch.isfinite(logits).all()):
            raise ValueError('Unexpected raw logits/cache')
        active=mask[:,position];distribution=logits[active].log_softmax(-1)
        selected=torch.multinomial(distribution.exp(),1,generator=generator)
        flat[active,position+1]=selected[:,0]
        logp[active,position]=distribution.gather(1,selected)[:,0]
        inputs=flat[:,position+1:position+2]
    codes=torch.stack([delayed[:,book,book+1:book+1+total] for book in range(books)],1)
    expected_inputs,labels=delay_targets(codes,seed_frames,special_token)
    if not torch.equal(expected_inputs,flat[:,:-1]) or not torch.equal(labels.transpose(1,2).ne(-100),valid):
        raise AssertionError('Sampling and SFT delay conventions differ')
    assert bool(torch.all(valid.sum((1,2))==books*frames)) and torch.equal(codes[:,:,:seed_frames],seed)
    return dict(codes=codes,token_logp=logp.reshape(batch,-1),valid=valid.reshape(batch,-1))


def replay_logp(forward,codes,seed_frames,special_token):
    """Differentiable teacher-forced probabilities for sampled actions only."""
    inputs,labels=delay_targets(codes,seed_frames,special_token)
    logits=forward(inputs,None,False).logits.float()
    batch,books,_=codes.shape;target=labels.transpose(1,2).reshape(batch*books,-1)
    if logits.shape!=(batch*books,target.shape[-1],special_token):raise ValueError('Wrong replay logits shape')
    valid=target.ne(-100)
    chosen=logits.log_softmax(-1).gather(-1,target.clamp_min(0)[...,None])[...,0]
    chosen=torch.where(valid,chosen,0.)
    return chosen.reshape(batch,-1),valid.reshape(batch,-1)
