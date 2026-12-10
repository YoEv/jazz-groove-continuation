import unittest
import torch
from torch import nn
from training.musicgen_adapter import delay_targets,attach_lora,disable_backbone_dropout,LoRALinear


class CodecAlignmentTests(unittest.TestCase):
    def test_backbone_dropout_off_without_disabling_adapter_dropout(self):
        class Decoder(nn.Module):
            def __init__(self):
                super().__init__();self.dropout=.1;self.fc1=nn.Linear(4,4);self.noise=nn.Dropout(.1)
            def forward(self,x):return self.noise(self.fc1(x))
        model=Decoder();disable_backbone_dropout(model)
        attach_lora(model,rank=2,dropout=.05)
        self.assertEqual(model.dropout,0.)
        self.assertEqual(model.noise.p,0.)
        self.assertIsInstance(model.fc1,LoRALinear)
        self.assertEqual(model.fc1.dropout.p,.05)
        x=torch.randn(3,4);model.eval();expected=model(x)
        model.train();torch.testing.assert_close(model(x),expected)
        with self.assertRaises(ValueError):disable_backbone_dropout(model)

    def test_delays_and_continuation_only_targets(self):
        codes=torch.tensor([[[10,11,12,13],[20,21,22,23]]])
        inputs,labels=delay_targets(codes,2,99)
        torch.testing.assert_close(inputs,torch.tensor([[99,10,11,12,13],[99,99,20,21,22]]))
        torch.testing.assert_close(labels[0,:,0],torch.tensor([-100,-100,12,13,-100]))
        torch.testing.assert_close(labels[0,:,1],torch.tensor([-100,-100,-100,22,23]))
        self.assertEqual(int((labels!=-100).sum()),4)

    def test_future_targets_do_not_change_pure_seed_decoder_inputs(self):
        a=torch.arange(32).reshape(1,4,8)
        b=a.clone();b[:,:,4:]+=100
        x,_=delay_targets(a,4,999);y,_=delay_targets(b,4,999)
        torch.testing.assert_close(x[:,:5],y[:,:5])

    def test_zero_adapter_preserves_base_and_only_adapter_is_updated(self):
        class Decoder(nn.Module):
            def __init__(self):
                super().__init__();self.q_proj=nn.Linear(4,4);self.fc1=nn.Linear(4,6)
            def forward(self,x):return self.fc1(self.q_proj(x))
        torch.manual_seed(4);model=Decoder();x=torch.randn(3,4)
        expected=model(x).detach();original={name:p.detach().clone() for name,p in model.named_parameters()}
        paths=attach_lora(model,rank=2,alpha=4,dropout=0)
        self.assertEqual(paths,['q_proj','fc1'])
        torch.testing.assert_close(model(x),expected)
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01)
        model(x).square().mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for name,p in model.named_parameters() if name.endswith('lora_B')))
        optimizer.step()
        for name,module in model.named_modules():
            if hasattr(module,'base'):
                torch.testing.assert_close(module.base.weight,original[name+'.weight'])
                torch.testing.assert_close(module.base.bias,original[name+'.bias'])


if __name__=='__main__':unittest.main()
