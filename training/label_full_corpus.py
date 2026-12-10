"""Annotate every stride-one window; preserve note provenance and mask missing AMT."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pretty_midi
from label_data import label_divisions
from literature_labels import VERSION,labels_from_onsets
LABEL_CODE_HASH=hashlib.sha256((Path(__file__).resolve().parents[1]/'literature_labels.py').read_bytes()+Path(__file__).read_bytes()).hexdigest()


def codec_weights(probability,observed,attribution,micro,available):
    confidence=attribution.sum(1)
    weight=1+.10*observed*(1+(1-probability))*confidence
    weight+=.05*observed*np.minimum(micro/.035,1)
    if not available:weight[:]=1.
    return weight.astype('float32')


@lru_cache(maxsize=8)
def notes_for(drums,bass):
    rows=[];errors=[]
    for instrument,path in enumerate([drums,bass]):
        if path is None:continue
        try:
            midi=pretty_midi.PrettyMIDI(path)
            for track in midi.instruments:
                for note in track.notes:
                    rows.append([note.start,note.end,note.pitch,note.velocity,instrument])
        except Exception as error:errors.append({'path':path,'error':type(error).__name__+': '+str(error)})
    array=np.asarray(sorted(rows),dtype=np.float64).reshape(-1,5)
    return array,errors


@lru_cache(maxsize=8)
def grid_for(path,numerator):
    with Path(path).open() as stream:bars=list(csv.DictReader(stream))
    beats=[];downbeats=[]
    for bar in bars:
        start=float(bar['start_time']);end=float(bar['end_time'])
        downbeats.append(start)
        beats.extend(start+(end-start)*i/numerator for i in range(numerator))
    beats.append(float(bars[-1]['end_time']))
    return np.asarray(sorted(set(beats))),np.asarray(downbeats)


def process(item):
    row,output=item;destination=Path(output)/'labels'/(row['window_id']+'.npz')
    if destination.exists():
        with np.load(destination,allow_pickle=False) as previous:
            assert str(previous['label_version'])==VERSION
            assert str(previous['label_code_sha256'])==LABEL_CODE_HASH
            assert str(previous['window_id'])==row['window_id']
            assert previous['dynamic_probability'].shape==(500,)
            note_count=int(previous['note_count']);available=bool(previous['rhythm_annotation_available'])
        return dict(row,labels_path=str(destination),label_version=VERSION),note_count,available,[]
    all_notes,errors=notes_for(row['drums_midi'],row['bass_midi']);start=row['start_seconds']
    selected=all_notes[(all_notes[:,0]>=start)&(all_notes[:,0]<start+15)].copy()
    carry=all_notes[(all_notes[:,0]<start)&(all_notes[:,1]>start)].copy()
    carry[:,0]-=start;carry[:,1]=np.minimum(carry[:,1]-start,5.)
    selected[:,0]-=start
    selected[:,1]=np.minimum(selected[:,1]-start,np.where(selected[:,0]<5,5.,15.))-selected[:,0]
    # columns: onset, boundary-clipped duration, pitch, velocity, instrument(0/1)
    payload=labels_from_onsets(selected[:,0])
    beats,downbeats=grid_for(row['bars_path'],row['numerator'])
    # Full chart is used ONLY for ground-truth division/microtiming supervision.
    first=max(0,np.searchsorted(beats,start)-1)
    last=min(len(beats),np.searchsorted(beats,start+15)+2)
    local_beats=(beats[first:last]-start).tolist()
    local_downbeats=(downbeats[(downbeats>=start-5)&(downbeats<=start+20)]-start).tolist()
    events=[dict(id=str(i),instrument='drums' if note[4]==0 else 'bass',onset_s=float(note[0])) for i,note in enumerate(selected)]
    divisions=label_divisions(events,local_beats,local_downbeats,
        {'divisions_per_beat':{'beat':1,'eighth':2,'triplet':3,'sixteenth':4},'division_tolerance_seconds':.035})
    names=['downbeat','beat','eighth','triplet','sixteenth','off_grid']
    codes=np.asarray([names.index(event['division']) for event in divisions],dtype=np.int8)
    offsets=np.asarray([event['offset_s'] for event in divisions],dtype=np.float32)
    frame_division=np.zeros((500,6),np.uint8);micro=np.zeros(500,np.float32)
    for i,note in enumerate(selected):
        if note[0]<5:continue
        frame=min(499,int((note[0]-5)*50+1e-8));frame_division[frame,codes[i]]=1
        micro[frame]=max(micro[frame],abs(offsets[i]))
    query=start+np.arange(500)/50+5
    beat_index=np.clip(np.searchsorted(beats,query,side='right')-1,0,len(beats)-2)
    quarter_duration=np.diff(beats)[beat_index]*row['denominator']/4
    tempo=60/quarter_duration
    available=row['drums_midi'] is not None and row['bass_midi'] is not None and not errors
    # Task-specific LABEL-WEIGHTED SFT, not a reward or a paper's training loss.
    # All frames keep weight >=1. No target-derived values enter model context.
    weight=codec_weights(payload['dynamic_probability'],payload['event_observed'],payload['attribution_weight'],micro,available)
    payload.update(notes=selected,carry_in_notes=carry,note_group_index=np.searchsorted(payload['onsets'],selected[:,0]),
        note_division=codes,note_microtiming_seconds=offsets,frame_division=frame_division,
        tempo_quarter_bpm=tempo.astype('float32'),codec_loss_weight=weight.astype('float32'),
        note_count=np.asarray(len(selected)),rhythm_annotation_available=np.asarray(available),
        label_code_sha256=np.asarray(LABEL_CODE_HASH),window_id=np.asarray(row['window_id']),drum_event_provenance=np.asarray(row['drum_event_provenance']),
        bass_event_provenance=np.asarray(row['bass_event_provenance']),
        division_provenance=np.asarray('annotated bars interpolated by catalog meter; supervision only'))
    assert payload['codec_loss_weight'].shape==(500,) and np.isfinite(weight).all()
    temporary=destination.with_suffix('.tmp')
    with temporary.open('wb') as stream:np.savez_compressed(stream,**payload)
    temporary.replace(destination)
    return dict(row,labels_path=str(destination),label_version=VERSION),len(selected),available,errors


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('artifacts/full-corpus-stride1'))
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();(a.root/'labels').mkdir(exist_ok=True)
    source_audit=json.loads((a.root/'audit.json').read_text());assert source_audit['covered_compositions']==76
    started=time.time();summary={'version':VERSION,'label_code_sha256':LABEL_CODE_HASH,'partitions':{},'errors':[]}
    for partition in ['train','validation','test']:
        rows=[json.loads(x) for x in (a.root/(partition+'.jsonl')).read_text().splitlines()]
        complete=0;notes=0;available=0
        temporary=a.root/('labeled_'+partition+'.tmp')
        with temporary.open('w') as out,ProcessPoolExecutor(max_workers=a.workers) as pool:
            for row,count,covered,errors in pool.map(process,((r,str(a.root)) for r in rows),chunksize=16):
                out.write(json.dumps(row)+'\n');complete+=1;notes+=count;available+=int(covered)
                summary['errors'].extend(errors)
                if complete%200==0:print(json.dumps({'phase':'label_full_corpus','partition':partition,'completed':complete,'total':len(rows),'seconds':time.time()-started}),flush=True)
        temporary.replace(a.root/('labeled_'+partition+'.jsonl'))
        summary['partitions'][partition]=dict(windows=complete,note_labels_including_window_overlap=notes,
            rhythm_annotation_available=available,missing_annotation_windows=complete-available)
    # Audit actual-data causal invariance, not only synthetic fixtures.
    rows=[json.loads(x) for x in (a.root/'labeled_train.jsonl').read_text().splitlines()]
    audited=[]
    for index in np.linspace(0,len(rows)-1,min(12,len(rows))).astype(int):
        row=rows[index]
        with np.load(row['labels_path'],allow_pickle=False) as stored:times=stored['onsets'].copy()
        full=labels_from_onsets(times);truncated=labels_from_onsets(times[times<8])
        for key in ['dynamic_probability','phase','phase_variance','attribution_weight','attribution_residual']:
            np.testing.assert_array_equal(full[key][:150],truncated[key][:150])
        audited.append(row['window_id'])
    summary.update(actual_window_future_invariance_audit=audited,seconds=time.time()-started,
        literature_notes='See LABEL_METHOD_AUDIT.md. PIPPET template and Desain kernel parameters are task adaptations.',
        training_contract='train_musicgen_full.py must consume codec_loss_weight; verify actual runtime weights/gradients. SFT, not RL')
    (a.root/'label_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
