"""Whole-corpus, composition-split manifest: 15 s windows at EXACT 1 s stride.

All catalog compositions and both takes are enumerated. Audio remains in the
source FLACs: overlapping windows are references, not duplicate PCM exports.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import soundfile as sf


def starts(duration,window=15.,stride=1.):
    if duration<window:return []
    return [index*stride for index in range(math.floor((duration-window)/stride+1e-9)+1)]


def composition_key(title):return re.sub(r'[^a-z0-9]','',title.casefold())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('data/JazzSAMBA'))
    p.add_argument('--catalog',type=Path,default=Path('artifacts/source/catalog/songs.csv'))
    p.add_argument('--output',type=Path,default=Path('artifacts/full-corpus-stride1'))
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    with a.catalog.open() as stream:catalog=list(csv.DictReader(stream))
    assert len(catalog)==76
    assignment={};title_split={}
    for protocol in ['async','sync']:
        for source,target in [('train','train'),('val','validation'),('test','test')]:
            for line in (a.root/protocol/'splits'/(source+'.txt')).read_text().splitlines():
                if not line.strip() or line.lstrip().startswith('#'):continue
                song=int(line);assert song not in assignment
                assignment[song]=target
    assert set(assignment)=={int(r['song_id']) for r in catalog}
    for row in catalog:
        key=composition_key(row['title']);split=assignment[int(row['song_id'])]
        if key in title_split and title_split[key]!=split:
            raise ValueError('Same composition crosses official protocols/splits; reconcile before windowing')
        title_split[key]=split
    handles={split:(a.output/(split+'.jsonl')).open('w') for split in ['train','validation','test']}
    counts={split:0 for split in handles};takes=[];missing=[];source_files={}
    try:
        for row in catalog:
            song=row['song_subdir_basename'];song_id=int(row['song_id'])
            protocol='sync' if row['synchronous']=='True' else 'async';split=assignment[song_id]
            for take in ['preferred','alternate']:
                base=a.root/protocol/'songs'/song/take
                drum_suffix='.debleeded.derived.flac' if protocol=='sync' else '.flac'
                paths=[base/('drums_left'+drum_suffix),base/('drums_right'+drum_suffix),base/'bass.flac']
                bars=base/'annotations/bars.csv'
                absent=[str(path) for path in paths+[bars] if not path.exists()]
                if absent:
                    missing.append(dict(song_id=song_id,take=take,files=absent));continue
                infos=[sf.info(path) for path in paths]
                if len({i.samplerate for i in infos})!=1:raise ValueError('Aligned stem sample rates differ')
                sr=infos[0].samplerate;duration=min(i.frames/sr for i in infos)
                times=starts(duration)
                drums=base/('drums.transcribed.derived.mid' if protocol=='sync' else 'drums.mid')
                bass=base/'bass.transcribed.derived.mid'
                entry=dict(song_id=song_id,title=row['title'],protocol=protocol,take=take,split=split,
                    source_stems=[str(path) for path in paths],bars_path=str(bars),
                    drums_midi=str(drums) if drums.exists() else None,
                    bass_midi=str(bass) if bass.exists() else None,
                    drum_event_provenance='automatic_transcription' if protocol=='sync' else 'captured_midi',
                    bass_event_provenance='automatic_transcription' if bass.exists() else 'missing',
                    drum_audio_provenance='corpus_debleeded_stems' if protocol=='sync' else 'isolated_recording',
                    sample_rate=sr,duration_seconds=duration,time_signature=row['time_signature'],
                    numerator=int(row['time_signature_numerator']),denominator=int(row['time_signature_denominator']),
                    genre=row['genre'],is_swung=row['is_swung']=='True',windows=len(times))
                takes.append(entry)
                for path in paths+[bars]+[p for p in [drums,bass] if p.exists()]:
                    name=str(path)
                    if name not in source_files:
                        h=hashlib.sha256()
                        with path.open('rb') as stream:
                            for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
                        source_files[name]=dict(bytes=path.stat().st_size,sha256=h.hexdigest())
                for start in times:
                    record=dict(**entry,window_id=f'{song}-{take}-{int(start):06d}',
                        start_seconds=start,start_sample=round(start*sr),window_seconds=15,
                        seed_seconds=5,continuation_seconds=10,stride_seconds=1,
                        downbeat_aligned=False)
                    handles[split].write(json.dumps(record)+'\n');counts[split]+=1
    finally:
        for handle in handles.values():handle.close()
    audit=dict(catalog_compositions=len(catalog),covered_compositions=len({x['song_id'] for x in takes}),
        takes=len(takes),windows=counts,stride_seconds=1,window_seconds=15,
        split_policy='official composition assignments before any overlapping window extraction',
        composition_splits={str(k):v for k,v in assignment.items()},missing=missing,
        missing_bass_midi_takes=sum(x['bass_midi'] is None for x in takes),
        source_recording_hours=sum(x['duration_seconds'] for x in takes)/3600,
        overlap_note='Neighbouring windows overlap by 14 seconds and are not independent samples')
    (a.output/'takes.json').write_text(json.dumps(takes,indent=2)+'\n')
    (a.output/'source_hashes.json').write_text(json.dumps(source_files,indent=2)+'\n')
    (a.output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit),flush=True)
    if audit['covered_compositions']!=76 or missing:
        raise RuntimeError('Incomplete source coverage; inspect audit rather than silently train a subset')


if __name__=='__main__':main()
