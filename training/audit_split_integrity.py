"""Independently check full-window coverage and cross-split source identity."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path


def cross_split_hash_collisions(sources):
    groups=defaultdict(list)
    for source in sources:groups[source['sha256']].append(source)
    return [rows for rows in groups.values() if len({r['split'] for r in rows})>1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('artifacts/full-corpus-stride1'))
    args=parser.parse_args();root=args.root
    takes=json.loads((root/'takes.json').read_text())
    hashes=json.loads((root/'source_hashes.json').read_text())
    registry={(r['song_id'],r['take']):r for r in takes}
    assert len(registry)==len(takes)==152
    assert len({r['song_id'] for r in takes})==76
    assert set(Counter(r['song_id'] for r in takes).values())=={2}
    assert all({r['take'] for r in takes if r['song_id']==song}=={'preferred','alternate'} for song in {r['song_id'] for r in takes})
    title_splits=defaultdict(set);sources=[]
    for take in takes:
        title=''.join(c for c in take['title'].casefold() if c.isalnum())
        title_splits[title].add(take['split'])
        for path in take['source_stems']:
            sources.append(dict(path=path,song_id=take['song_id'],take=take['take'],split=take['split'],sha256=hashes[path]['sha256']))
    assert all(len(splits)==1 for splits in title_splits.values()),'A composition title crosses partitions'
    assert len(sources)==len({r['path'] for r in sources})==456
    collisions=cross_split_hash_collisions(sources)
    assert not collisions,'Identical source audio exists across partitions; investigate before training'
    window_ids=set();positions=defaultdict(set);counts={};composition_counts={}
    for partition in ['train','validation','test']:
        counts[partition]=0;songs=set()
        with (root/(partition+'.jsonl')).open() as stream:
            for line in stream:
                row=json.loads(line);key=(row['song_id'],row['take']);take=registry[key]
                assert row['split']==take['split']==partition
                assert row['window_id'] not in window_ids;window_ids.add(row['window_id'])
                start=row['start_seconds'];assert start==int(start) and start>=0
                assert row['window_seconds']==15 and row['seed_seconds']==5 and row['continuation_seconds']==10
                assert row['stride_seconds']==1 and start+15<=take['duration_seconds']+1e-9
                assert row['sample_rate']==take['sample_rate']
                assert row['start_sample']==int(start)*take['sample_rate']
                assert row['source_stems']==take['source_stems'] and row['bars_path']==take['bars_path']
                assert row['drums_midi']==take['drums_midi'] and row['bass_midi']==take['bass_midi']
                assert int(start) not in positions[key];positions[key].add(int(start))
                songs.add(row['song_id']);counts[partition]+=1
        composition_counts[partition]=len(songs)
    assert composition_counts=={'train':60,'validation':8,'test':8}
    for key,take in registry.items():
        expected=max(0,math.floor(take['duration_seconds']-15+1e-9)+1)
        actual=positions[key]
        assert len(actual)==expected==take['windows'],('Missing or duplicated windows',key)
        if expected:assert min(actual)==0 and max(actual)==expected-1
    assert counts==json.loads((root/'audit.json').read_text())['windows']
    result=dict(status='complete',compositions=composition_counts,takes=len(takes),source_audio_files=len(sources),
        windows=counts,total_windows=len(window_ids),one_second_grid_complete_for_all_takes=True,
        composition_and_take_partition_disjoint=True,cross_partition_identical_source_audio=collisions,
        manifest_sha256={p:hashlib.sha256((root/(p+'.jsonl')).read_bytes()).hexdigest() for p in counts},
        scope='Our composition/take/source-file splits and window offsets; not a claim about pretrained-model data or semantic similarity between different compositions.')
    destination=root/'split_integrity_audit.json';temporary=destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(destination)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
