import unittest
import torch
from training.label_losses import label_weighted_loss

class LabelLossTests(unittest.TestCase):
    def test_reference_kl_and_label_weights_change_actual_gradient(self):
        torch.manual_seed(7)
        labels=torch.full((1,753,4),-100,dtype=torch.long)
        for k in range(4):labels[0,250+k:750+k,k]=torch.arange(500)%8
        initial=torch.randn(4,753,8)
        reference=initial.clone()
        baseline=initial.clone().requires_grad_()
        loss,plain,kl=label_weighted_loss(baseline,reference,labels,torch.ones(1,500))
        torch.testing.assert_close(loss,plain);self.assertLess(float(kl.detach()),1e-6)
        loss.backward();first=baseline.grad.clone()
        alternative=initial.clone().requires_grad_();weights=torch.ones(1,500);weights[:,0]=2
        weighted,_,_=label_weighted_loss(alternative,reference,labels,weights)
        weighted.backward()
        self.assertFalse(torch.equal(first,alternative.grad))
        # Every seed position remains excluded from both losses.
        self.assertEqual(float(alternative.grad[:,:250].abs().sum()),0.)
        shifted=initial.clone().requires_grad_();shifted.data[...,0]+=1
        _,_,different_kl=label_weighted_loss(shifted,reference,labels,torch.ones(1,500))
        self.assertGreater(float(different_kl.detach()),0.)

if __name__=='__main__':unittest.main()
