"""Full-corpus MusicGen LoRA: literature-label weighted SFT + base-reference KL.

4,000 actual optimizer updates; no claim that codec SFT is musical-event RL.
Checkpoint eligibility requires no validation-composition NLL regression.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time


def atomic(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('artifacts/full-corpus-stride1'))
    p.add_argument('--output',type=Path,default=Path('outputs/musicgen-full-labels-4000-001'))
    p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--accumulation',type=int,default=8)
    p.add_argument('--learning-rate',type=float,default=1e-5)
    p.add_argument('--reference-kl',type=float,default=.1)
    p.add_argument('--eval-every',type=int,default=200)
    p.add_argument('--batch-config',type=Path,default=Path('ops/full-training-batch.json'))
    p.add_argument('--config',type=Path,default=Path('configs/full_training.yaml'))
    p.add_argument('--codec-cache',type=Path,help='Use a shared cache for the two matched loss conditions')
    p.add_argument('--resume',type=Path,help='Explicit checkpoint from this output; never starts a duplicate job')
    p.add_argument('--uniform-continuation-loss',action='store_true',
                   help='Use unit continuation weights while retaining the frozen-original KL')
    p.add_argument('--stop-after-step',type=int,
                   help='Evaluate and save a resumable prefix without changing the full learning-rate schedule')
    a=p.parse_args()
    if a.stop_after_step is not None and not 1<=a.stop_after_step<a.steps:
        p.error('--stop-after-step must precede the configured final step')
    import numpy as np
    import torch
    import torch.nn.functional as F
    import transformers
    import yaml
    from transformers import AutoProcessor,MusicgenForConditionalGeneration
    from training.full_dataset import FullDataset,prompt_for
    from training.label_losses import label_weighted_loss
    from training.musicgen_adapter import attach_lora,disable_backbone_dropout,LoRALinear,adapter_state,delay_targets
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    assert torch.cuda.is_available()
    audit=json.loads((a.data/'audit.json').read_text())
    split_audit=json.loads((a.data/'split_integrity_audit.json').read_text())
    assert split_audit['status']=='complete' and split_audit['one_second_grid_complete_for_all_takes']
    assert split_audit['composition_and_take_partition_disjoint'] and not split_audit['cross_partition_identical_source_audio']
    assert split_audit['windows']==audit['windows']
    for partition,digest in split_audit['manifest_sha256'].items():
        assert hashlib.sha256((a.data/(partition+'.jsonl')).read_bytes()).hexdigest()==digest
    assert audit['covered_compositions']==76 and audit['stride_seconds']==1 and not audit['missing']
    if not a.uniform_continuation_loss:
        labels_audit=json.loads((a.data/'label_audit.json').read_text())
        assert len(labels_audit['actual_window_future_invariance_audit'])==12
        current_label_hash=hashlib.sha256(Path('literature_labels.py').read_bytes()+Path('training/label_full_corpus.py').read_bytes()).hexdigest()
        assert labels_audit['label_code_sha256']==current_label_hash,'Label source changed after generation'
    a.output.mkdir(parents=True,exist_ok=bool(a.resume))
    configuration=yaml.safe_load(a.config.read_text())
    assert configuration['data']['window_seconds']==15 and configuration['data']['stride_seconds']==1
    assert configuration['training']['optimizer_updates']==a.steps
    assert configuration['training']['learning_rate']==a.learning_rate
    assert configuration['training']['reference_kl_coefficient']==a.reference_kl
    if a.resume:
        assert a.output.resolve() in a.resume.resolve().parents
        assert (a.output/'config_snapshot.yaml').read_bytes()==a.config.read_bytes()
    else:shutil.copy2(a.config,a.output/'config_snapshot.yaml')
    for path in ['literature_labels.py','train_musicgen_full.py','training/full_corpus.py','training/label_full_corpus.py',
                 'training/full_dataset.py','training/musicgen_adapter.py','training/label_losses.py','training/audit_split_integrity.py','label_data.py','evaluate_musicgen_full.py']:
        target=a.output/'source'/path;target.parent.mkdir(parents=True,exist_ok=True)
        if a.resume:assert target.read_bytes()==Path(path).read_bytes(),'Resume requires the frozen run source'
        else:shutil.copy2(path,target)
    model_id='facebook/musicgen-large';revision='15ccdc92099879e47b6da12c350cdb71d4eab3ca'
    processor=AutoProcessor.from_pretrained(model_id,revision=revision)
    model=MusicgenForConditionalGeneration.from_pretrained(model_id,revision=revision,torch_dtype=torch.bfloat16).cuda().eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    original_dropout=disable_backbone_dropout(model.decoder)
    targets=attach_lora(model.decoder,rank=8,alpha=16,dropout=.05)
    model.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.config.use_cache=False;model.decoder.config.use_cache=False
    adapters=[m for m in model.decoder.modules() if isinstance(m,LoRALinear)]
    trainable=[p for p in model.parameters() if p.requires_grad]
    cache=a.codec_cache or a.output/'codec_cache'
    manifest_prefix='' if a.uniform_continuation_loss else 'labeled_'
    train_manifest=a.data/(manifest_prefix+'train.jsonl')
    validation_manifest=a.data/(manifest_prefix+'validation.jsonl')
    # The historical cache suffix is a filename namespace. Entries contain
    # only audio codec IDs and were encoded without loading the rhythm labels.
    cache_version=configuration['labels']['version'] if a.uniform_continuation_loss else None
    train=FullDataset(train_manifest,processor,model.audio_encoder,cache,cache_label_version=cache_version)
    validation=FullDataset(validation_manifest,processor,model.audio_encoder,cache,cache_label_version=cache_version)
    train_ids={x['song_id'] for x in train.rows};val_ids={x['song_id'] for x in validation.rows}
    assert len(train_ids)==60 and len(val_ids)==8 and not train_ids&val_ids
    # Fixed interior windows; avoid selecting only count-ins/take boundaries.
    val_rows=[]
    for song in sorted(val_ids):
        preferred=[r for r in validation.rows if r['song_id']==song and r['take']=='preferred']
        alternate=[r for r in validation.rows if r['song_id']==song and r['take']=='alternate']
        for quantile in [.25,.75]:val_rows.append(preferred[round((len(preferred)-1)*quantile)])
        val_rows.append(alternate[round((len(alternate)-1)*.5)])
    atomic(a.output/'validation_selection.json',val_rows)
    # Enumerate the entire corpus before repeating any window. If necessary,
    # raise accumulation to cover one full shuffled pass within the 4k budget.
    micro_batch=1;batch_evidence=None
    if a.batch_config.exists():
        batch_evidence=json.loads(a.batch_config.read_text())
        report=Path(batch_evidence['smoke_report'])
        assert hashlib.sha256(report.read_bytes()).hexdigest()==batch_evidence['smoke_sha256']
        confirmed=json.loads(report.read_text());assert confirmed['status']=='complete'
        micro_batch=int(batch_evidence['micro_batch']);assert confirmed['batch_size']==micro_batch
        data_report=Path(batch_evidence['data_smoke_report'])
        assert hashlib.sha256(data_report.read_bytes()).hexdigest()==batch_evidence['data_smoke_sha256']
        checked=json.loads(data_report.read_text());assert checked['status']=='complete' and checked['actual_window_future_invariance']
        a.accumulation=int(batch_evidence['accumulation'])
    a.accumulation=max(a.accumulation,math.ceil(len(train.rows)/(a.steps*micro_batch)))
    order=list(range(len(train.rows)));random.shuffle(order);position=0;passes=0;seen=set()
    # Style is an explicit external text condition. Chart tempo/beat phase,
    # future note labels and expectancy values NEVER enter encoder context.
    captions={prompt_for(r) for r in train.rows+val_rows}|{''};text_cache={}
    for caption in sorted(captions):
        inputs=processor(text=[caption],return_tensors='pt',padding=True)
        mask=inputs['attention_mask'].cuda()
        with torch.no_grad():hidden=model.text_encoder(input_ids=inputs['input_ids'].cuda(),attention_mask=mask).last_hidden_state.detach()
        if caption=='':
            # Official MusicGen CFG null condition is zero encoder states AND
            # zero attention mask, not T5's embedding for an empty string.
            hidden=torch.zeros_like(hidden);mask=torch.zeros_like(mask)
        text_cache[caption]=(hidden,mask)
    runtime=dict(model=model_id,revision=revision,precision='bfloat16',rank=8,alpha=16,
        backbone_dropout=0,adapter_dropout=.05,learning_rate=a.learning_rate,
        reference_kl=a.reference_kl,reference='original frozen model, adapters disabled; exact token KL',
        micro_batch=micro_batch,accumulation=a.accumulation,target_steps=a.steps,
        effective_batch=micro_batch*a.accumulation,batch_fit_evidence=batch_evidence,
        optimizer='AdamW',betas=[.9,.95],weight_decay=.01,gradient_clip=1.,warmup_steps=100,
        trainable_parameters=sum(p.numel() for p in trainable),target_modules=targets,
        train_compositions=len(train_ids),training_windows=len(train.rows),
        validation_compositions=len(val_ids),validation_windows=len(val_rows),stride_seconds=1,
        sampler='shuffle all training windows without replacement; repeat only after a complete pass',conditioning_dropout=.1,
        objective='continuation-only literature-label-weighted codec CE + original reference KL; SFT, not RL',
        label_version=None if a.uniform_continuation_loss else labels_audit['version'],
        labels_consumed='codec_loss_weight: onset, PIPPET expectancy, Desain attribution, division microtiming',
        seed_policy='read/resample/encode isolated 5 s independently; discard whole-window seed codes',
        original_config_dropout=original_dropout,gpu=torch.cuda.get_device_name(),torch_version=str(torch.__version__),
        transformers_version=transformers.__version__,rl_updates=0,active_adapter=None)
    if a.uniform_continuation_loss:
        runtime.update(objective='continuation-only uniform codec CE + original reference KL; SFT, not RL',
                       labels_consumed='none; all continuation weights equal one')
    if a.codec_cache is not None:
        runtime['codec_cache']=str(cache)
    input_files=[train_manifest,validation_manifest,a.data/'audit.json',a.data/'source_hashes.json',
                 a.data/'split_integrity_audit.json']
    if not a.uniform_continuation_loss:
        input_files.append(a.data/'label_audit.json')
    hashes={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in input_files}
    if a.resume:
        assert json.loads((a.output/'runtime.json').read_text())==runtime
        assert json.loads((a.output/'input_hashes.json').read_text())==hashes
    else:
        atomic(a.output/'runtime.json',runtime);atomic(a.output/'input_hashes.json',hashes)
    # The source directory is immutable after this audit. Each cached seed
    # independently excludes target audio even at the resampling boundary.
    optimizer=torch.optim.AdamW(trainable,lr=a.learning_rate,betas=(.9,.95),weight_decay=.01)

    @contextmanager
    def original():
        for module in adapters:module.adapter_scale=0.
        try:yield
        finally:
            for module in adapters:module.adapter_scale=1.

    def logits(codes,caption):
        if codes.ndim==2:codes=codes[None]
        inputs,target=delay_targets(codes.cuda(),250,2048)
        if isinstance(caption,str):caption=[caption]
        hidden=torch.nn.utils.rnn.pad_sequence([text_cache[c][0][0] for c in caption],batch_first=True)
        mask=torch.nn.utils.rnn.pad_sequence([text_cache[c][1][0] for c in caption],batch_first=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=model(encoder_outputs=(hidden,),attention_mask=mask,decoder_input_ids=inputs,use_cache=False)
        return out.logits,target

    def evaluate():
        model.eval();records=[]
        with torch.no_grad():
            for row in val_rows:
                output,target=logits(validation.codes(row),prompt_for(row))
                aligned=target.transpose(1,2).reshape(4,-1)
                nll=F.cross_entropy(output.float().reshape(-1,2048),aligned.reshape(-1),ignore_index=-100)
                records.append(dict(window_id=row['window_id'],song_id=row['song_id'],nll=float(nll)))
        songs={str(song):float(np.mean([r['nll'] for r in records if r['song_id']==song])) for song in sorted(val_ids)}
        return dict(composition_macro_nll=float(np.mean(list(songs.values()))),per_composition=songs,windows=records)

    if a.resume:baseline=json.loads((a.output/'baseline_validation.json').read_text())
    else:
        baseline=evaluate();atomic(a.output/'baseline_validation.json',baseline)
    # Zero B exactly reproduces the original baseline; preserve an eligible
    # step-zero fallback even if every adapted checkpoint regresses somewhere.
    best=baseline['composition_macro_nll'];best_step=0
    start_step=1;prior_wall=0.;record={}
    if a.resume:
        state=torch.load(a.resume,map_location='cpu',weights_only=True)
        assert state['config']==runtime and 0<state['step']<=a.steps
        report=model.decoder.load_state_dict(state['adapter'],strict=False)
        assert not report.unexpected_keys and not any('lora_' in k for k in report.missing_keys)
        optimizer.load_state_dict(state['optimizer'])
        start_step=int(state['step'])+1;prior_wall=state.get('wall_seconds_accumulated',0.)
        order=state['sampler_order'];position=state['sampler_position'];passes=state['completed_passes'];seen=set(state['seen_window_ids'])
        torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng']);random.setstate(state['python_rng'])
        selected=json.loads((a.output/'best_eligible.json').read_text());best_step=selected['step'];best=selected['validation']['composition_macro_nll']
        log=a.output/'train_metrics.jsonl';lines=log.read_text().splitlines();kept=[];tail=[]
        for line in lines:
            (kept if json.loads(line)['step']<start_step else tail).append(line)
        stamp=str(int(time.time()))
        if tail:
            (a.output/('interrupted_metrics_'+stamp+'.jsonl')).write_text('\n'.join(tail)+'\n')
            temporary=log.with_suffix('.tmp');temporary.write_text('\n'.join(kept)+'\n');temporary.replace(log)
        record=json.loads(kept[-1]) if kept else {}
        with (a.output/'resume_history.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(unix=time.time(),checkpoint=str(a.resume),next_step=start_step,uncheckpointed_updates_replayed=len(tail)))+'\n')
    else:
        torch.save(adapter_state(model.decoder),a.output/'best_eligible_adapter.pt')
        atomic(a.output/'best_eligible.json',dict(step=0,validation=baseline,adapter='original-equivalent zero B',active_adapter=None))
        model.eval();audit_row=train.rows[0];codes=train.codes(audit_row)
        with torch.no_grad():expected,_=logits(codes,prompt_for(audit_row))
        model.decoder.train()
        with torch.no_grad():observed,_=logits(codes,prompt_for(audit_row))
        assert float((expected.float()-observed.float()).abs().mean())<.05
        atomic(a.output/'initial_mode_audit.json',dict(mean_absolute_logit_difference=float((expected.float()-observed.float()).abs().mean())))
        del expected,observed
    started=time.perf_counter()
    last_step=a.stop_after_step or a.steps
    if last_step<start_step:
        p.error('Requested stop step was already reached by the resume checkpoint')
    for step in range(start_step,last_step+1):
        model.decoder.train();model.text_encoder.eval();model.audio_encoder.eval()
        optimizer.zero_grad(set_to_none=True);total_ce=total_plain=total_kl=0.;examples=[];weights_seen=[]
        torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
        for _ in range(a.accumulation):
            batch=[];caption=[]
            for _ in range(micro_batch):
                if position==len(order):
                    random.shuffle(order);position=0;passes+=1
                row=train.rows[order[position]];position+=1;seen.add(row['window_id']);examples.append(row['window_id'])
                batch.append(row);caption.append('' if random.random()<.1 else prompt_for(row))
            codes=train.codes_many(batch)
            if a.uniform_continuation_loss:
                weights=torch.ones((len(batch),codes.shape[-1]-250),device='cuda')
            else:
                weights=torch.stack([train.weights(row) for row in batch]).cuda()
            weights_seen.extend([float(w.max()) for w in weights])
            with original(),torch.no_grad():reference,_=logits(codes,caption)
            output,target=logits(codes,caption)
            ce,plain,kl=label_weighted_loss(output,reference,target,weights)
            loss=ce+a.reference_kl*kl
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite label/reference loss')
            (loss/a.accumulation).backward()
            total_ce+=float(ce.detach());total_plain+=float(plain.detach());total_kl+=float(kl.detach())
            del output,reference,loss,ce,plain,kl
        if step==1:
            assert any(p.grad is not None and bool(torch.any(p.grad!=0)) for n,p in model.named_parameters() if n.endswith('lora_B'))
        norm=torch.nn.utils.clip_grad_norm_(trainable,1.)
        if not torch.isfinite(norm):raise FloatingPointError('Nonfinite gradients')
        fraction=max(0.,(step-100)/max(1,a.steps-100))
        lr=a.learning_rate*min(1.,step/100)*(.1+.9*.5*(1+math.cos(math.pi*min(1.,fraction))))
        for group in optimizer.param_groups:group['lr']=lr
        optimizer.step();torch.cuda.synchronize()
        record=dict(step=step,weighted_ce=total_ce/a.accumulation,unweighted_ce=total_plain/a.accumulation,
            reference_kl=total_kl/a.accumulation,grad_norm=float(norm),learning_rate=lr,
            seconds=time.perf_counter()-tick,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
            sampled_window_ids=examples,maximum_label_weights=weights_seen,
            unique_training_windows_seen=len(seen),completed_full_passes=passes+int(position==len(order)))
        if step%a.eval_every==0 or step==last_step:
            score=evaluate();record['validation']=score
            eligible=all(value<=baseline['per_composition'][song] for song,value in score['per_composition'].items())
            record['no_validation_composition_regressed']=eligible
            if eligible and score['composition_macro_nll']<best:
                best=score['composition_macro_nll'];best_step=step
                torch.save(adapter_state(model.decoder),a.output/'best_eligible_adapter.pt')
                atomic(a.output/'best_eligible.json',dict(step=step,validation=score,active_adapter=None,listening_review='pending'))
        if step==1 or step%100==0 or step==last_step:
            state=dict(step=step,adapter=adapter_state(model.decoder),optimizer=optimizer.state_dict(),
                config=runtime,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),python_rng=random.getstate(),
                sampler_order=order,sampler_position=position,completed_passes=passes,seen_window_ids=sorted(seen),
                wall_seconds_accumulated=prior_wall+time.perf_counter()-started)
            temporary=a.output/'checkpoint.tmp';torch.save(state,temporary);temporary.replace(a.output/f'step-{step:04d}.pt')
        with (a.output/'train_metrics.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
        atomic(a.output/'status.json',dict(phase='training',step=step,target=a.steps,best_eligible_step=best_step,latest=record))
        print(json.dumps(record),flush=True)
    if a.stop_after_step is not None:
        atomic(a.output/'status.json',dict(phase='prefix_complete',step=last_step,target=a.steps,
                                             best_eligible_step=best_step,latest=record))
        return
    atomic(a.output/'training_result.json',dict(status='complete',optimizer_steps=a.steps,
        best_eligible_step=best_step,baseline_macro_nll=baseline['composition_macro_nll'],best_eligible_macro_nll=best,
        final_validation=record.get('validation'),
        final_checkpoint_no_validation_composition_regressed=record.get('no_validation_composition_regressed'),
        wall_seconds=prior_wall+time.perf_counter()-started,rl_updates=0,active_adapter=None,
        quality_review='pending; validation eligibility is not a listening result'))
    atomic(a.output/'status.json',dict(phase='evaluating_frozen_candidate_and_original',step=a.steps,target=a.steps,best_eligible_step=best_step,active_adapter=None))
    model.cpu();del model,optimizer,trainable,adapters,state
    torch.cuda.empty_cache()
    if a.resume and (a.output/'evaluation').exists():
        (a.output/'evaluation').rename(a.output/('evaluation_interrupted_'+str(int(time.time()))))
    subprocess.run([sys.executable,'evaluate_musicgen_full.py','--training',str(a.output),'--data',str(a.data)],check=True)
    atomic(a.output/'status.json',dict(phase='complete',step=a.steps,target=a.steps,best_eligible_step=best_step,active_adapter=None))


if __name__=='__main__':main()
