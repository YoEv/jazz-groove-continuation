from types import SimpleNamespace
import unittest
import torch
from torch import nn
from training.codec_policy_rollout import sample_codes,replay_logp


class TinyHistoryPolicy(nn.Module):
    def __init__(self):
        super().__init__();self.embedding=nn.Embedding(8,7)
    def forward(self,ids,past,use_cache):
        whole=ids if past is None else torch.cat([past,ids],1)
        logits=self.embedding(whole).cumsum(1)[:,-ids.shape[-1]:]
        return SimpleNamespace(logits=logits,past_key_values=whole if use_cache else None)


class CodecPolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(6);self.policy=TinyHistoryPolicy();self.seed=torch.tensor([[[1,2],[3,4]],[[2,1],[4,3]]])
    def test_cached_sampling_matches_differentiable_full_replay(self):
        sampled=sample_codes(self.policy,self.seed,3,7,generator=torch.Generator().manual_seed(8))
        logp,valid=replay_logp(self.policy,sampled['codes'],2,7)
        self.assertTrue(torch.equal(valid,sampled['valid']))
        torch.testing.assert_close(logp,sampled['token_logp'],atol=1e-6,rtol=1e-6)
        self.assertTrue(torch.equal(valid.sum(1),torch.tensor([6,6])))
        (-logp.sum()).backward();self.assertGreater(float(self.policy.embedding.weight.grad.abs().sum()),0)
    def test_forced_positions_have_zero_log_probability_and_seed_is_preserved(self):
        sampled=sample_codes(self.policy,self.seed,3,7)
        self.assertTrue(torch.equal(sampled['codes'][:,:,:2],self.seed))
        self.assertTrue(torch.all(sampled['token_logp'][~sampled['valid']]==0))
        self.assertTrue(torch.all((sampled['codes']>=0)&(sampled['codes']<7)))
    def test_reject_invalid_seed_and_empty_horizon(self):
        for seed,frames in [(self.seed.float(),3),(self.seed,0),(torch.full_like(self.seed,7),3),(self.seed[:0],3),(self.seed[:,:0],3)]:
            with self.assertRaises(ValueError):sample_codes(self.policy,seed,frames,7)
