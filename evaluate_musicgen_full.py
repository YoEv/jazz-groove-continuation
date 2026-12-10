"""After frozen 4k training: original/selected candidate on validation and test.

Test results never select a checkpoint. No adapter is activated automatically.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time


def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training',type=Path,required=True);p.add_argument('--data',type=Path,required=True)
    a=p.parse_args();output=a.training/'evaluation';output.mkdir(exist_ok=False)
    selected=json.loads((a.training/'best_eligible.json').read_text());weights=a.training/'best_eligible_adapter.pt'
    save(output/'selection_frozen_before_test.json',dict(selected_step=selected['step'],
        selection_set='eight validation compositions only',adapter_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),unix=time.time(),active_adapter=None))
    import numpy as np
    import soundfile as sf
    import torch
    import torch.nn.functional as F
    from transformers import AutoProcessor,MusicgenForConditionalGeneration
    from training.musicgen_adapter import attach_lora,disable_backbone_dropout,delay_targets
    from training.full_dataset import FullDataset,prompt_for
    revision='15ccdc92099879e47b6da12c350cdb71d4eab3ca';name='facebook/musicgen-large'
    processor=AutoProcessor.from_pretrained(name,revision=revision)
    model=MusicgenForConditionalGeneration.from_pretrained(name,revision=revision,torch_dtype=torch.bfloat16).cuda().eval()
    disable_backbone_dropout(model.decoder);attach_lora(model.decoder);model.eval()
    val=FullDataset(a.data/'labeled_validation.jsonl',processor,model.audio_encoder,a.training/'codec_cache')
    test=FullDataset(a.data/'labeled_test.jsonl',processor,model.audio_encoder,a.training/'codec_cache')
    tuning_rows=json.loads((a.training/'validation_selection.json').read_text())
    # Final comparison scans both takes throughout each held-out recording,
    # using nonoverlapping windows to avoid redundant fourteen-second overlap.
    # The complete stride-one data/label manifests are retained unchanged.
    val_rows=[r for r in val.rows if int(r['start_seconds'])%15==0]
    test_rows=[r for r in test.rows if int(r['start_seconds'])%15==0]
    assert len({r['song_id'] for r in test_rows})==8
    assert not {r['song_id'] for r in val_rows}&{r['song_id'] for r in test_rows}
    save(output/'test_selection.json',test_rows)
    cases=[('validation',r,val) for r in val_rows]+[('test',r,test) for r in test_rows]
    records=[dict(partition=part,window_id=r['window_id'],song_id=r['song_id']) for part,r,_ in cases]
    preview={}
    for r in tuning_rows:preview.setdefault(r['song_id'],r)
    text_cache={}
    for caption in {prompt_for(r) for _,r,_ in cases}|{prompt_for(r) for r in preview.values()}:
        text=processor(text=[caption],return_tensors='pt',padding=True)
        mask=text['attention_mask'].cuda()
        with torch.inference_mode():hidden=model.text_encoder(input_ids=text['input_ids'].cuda(),attention_mask=mask).last_hidden_state
        text_cache[caption]=(hidden,mask)
    audio=[]
    selected_condition='original' if selected['step']==0 else ('step4000' if selected['step']==4000 else 'selected')
    conditions=['original','step4000']+(['selected'] if selected_condition=='selected' else [])
    for condition in conditions:
        if condition!='original':
            state=torch.load(a.training/'step-4000.pt',map_location='cpu',weights_only=True)['adapter'] if condition=='step4000' else torch.load(weights,map_location='cpu',weights_only=True)
            report=model.decoder.load_state_dict(state,strict=False)
            assert not report.unexpected_keys and not any('lora_' in k for k in report.missing_keys)
        model.eval();folder=output/condition;folder.mkdir()
        for index,(_,row,dataset) in enumerate(cases):
            inputs,target=delay_targets(dataset.codes(row)[None].cuda(),250,2048)
            hidden,mask=text_cache[prompt_for(row)]
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                result=model(encoder_outputs=(hidden,),attention_mask=mask,decoder_input_ids=inputs,use_cache=False)
                loss=F.cross_entropy(result.logits.float().reshape(-1,2048),target.transpose(1,2).reshape(-1),ignore_index=-100)
            records[index][condition+'_nll']=float(loss)
        for row in preview.values():
            seed=val.audio(row,seed_only=True)
            inputs=processor(audio=seed,sampling_rate=32000,text=[prompt_for(row)],return_tensors='pt',padding=True)
            inputs={k:v.to('cuda',torch.bfloat16) if v.is_floating_point() else v.cuda() for k,v in inputs.items()}
            torch.manual_seed(42)
            with torch.inference_mode():wave=model.generate(**inputs,do_sample=True,temperature=1.,top_k=250,top_p=1.,guidance_scale=3.,max_new_tokens=504)
            array=wave[0].float().cpu().numpy().T
            assert len(array)>=480000 and np.isfinite(array).all()
            continuation=array[160000:480000];rms=float(np.sqrt(np.mean(continuation**2)))
            assert rms>1e-6
            path=folder/(row['window_id']+'-42.wav');sf.write(path,continuation,32000,subtype='FLOAT')
            restored,rate=sf.read(path,dtype='float32',always_2d=True)
            assert rate==32000 and np.array_equal(restored,continuation)
            audio.append(dict(condition=condition,window_id=row['window_id'],path=str(path.relative_to(a.training)),seconds=10,rms=rms,seed=42,subtype='FLOAT',
                peak=float(np.max(np.abs(continuation))),above_full_scale_fraction=float(np.mean(np.abs(continuation)>1)),
                bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            print(json.dumps(audio[-1]),flush=True)
    from training.evaluation_integrity import verify_scores
    expected=[dict(partition=part,song_id=row['song_id'],window_id=row['window_id']) for part,row,_ in cases]
    integrity=verify_scores(records,expected,conditions)
    assert all(p['compositions']==8 for p in integrity['partitions'].values())
    save(output/'score_integrity.json',integrity)
    per_song=[]
    for song in sorted({r['song_id'] for r in records}):
        group=[r for r in records if r['song_id']==song]
        original=float(np.mean([r['original_nll'] for r in group]));candidate=float(np.mean([r[selected_condition+'_nll'] for r in group]));last=float(np.mean([r['step4000_nll'] for r in group]))
        per_song.append(dict(song_id=song,partition=group[0]['partition'],windows=len(group),original_nll=original,selected_nll=candidate,step4000_nll=last,
            delta_selected_minus_original=candidate-original,delta_step4000_minus_original=last-original))
    save(output/'paired_nll.json',records);save(output/'per_composition.json',per_song);save(output/'audio_audit.json',audio)
    save(output/'status.json',dict(phase='complete',selected_step=selected['step'],validation_compositions=8,test_compositions=8,
        paired_audio_conditions=len(audio),conditions=conditions,selected_condition=selected_condition,
        validation_windows=len(val_rows),test_windows=len(test_rows),evaluation_stride_seconds=15,
        selected_test_compositions_regressed=[r['song_id'] for r in per_song if r['partition']=='test' and r['delta_selected_minus_original']>0],
        step4000_test_compositions_regressed=[r['song_id'] for r in per_song if r['partition']=='test' and r['delta_step4000_minus_original']>0],
        active_adapter=None,listening_review='pending; no automatic adoption',rl_updates=0))


if __name__=='__main__':main()
