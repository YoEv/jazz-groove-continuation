"""Fail-closed paired-score checks; composition means stay separate by split."""
import math
from statistics import fmean


def verify_scores(records,expected,conditions):
    keys=lambda rows:[(r['partition'],r['song_id'],r['window_id']) for r in rows]
    actual=keys(records);wanted=keys(expected)
    if not records or len(set(actual))!=len(actual) or len(set(wanted))!=len(wanted) or set(actual)!=set(wanted):
        raise ValueError('Missing, duplicate or unexpected paired windows')
    splits={part:{r['song_id'] for r in records if r['partition']==part} for part in ['validation','test']}
    if set(r['partition'] for r in records)!=set(splits) or splits['validation']&splits['test']:
        raise ValueError('Invalid or overlapping held-out partitions')
    if len(conditions)!=len(set(conditions)) or not {'original','step4000'}<=set(conditions):
        raise ValueError('Invalid comparison conditions')
    for row in records:
        for condition in conditions:
            value=row.get(condition+'_nll')
            if not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value) or value<0:
                raise ValueError('Missing, negative or nonfinite paired NLL')
    result={}
    for part,songs in splits.items():
        per_song={str(song):{c:fmean(r[c+'_nll'] for r in records if r['partition']==part and r['song_id']==song)
            for c in conditions} for song in sorted(songs)}
        result[part]=dict(windows=sum(r['partition']==part for r in records),compositions=len(songs),
            composition_macro_nll={c:fmean(row[c] for row in per_song.values()) for c in conditions},
            per_composition_nll=per_song,
            regressed_against_original={c:[song for song,row in per_song.items() if row[c]>row['original']]
                for c in conditions if c!='original'})
    return dict(status='complete',paired_windows=len(records),partitions=result,
        interpretation='Codec NLL against original; not listening quality or approval to activate',active_adapter=None)
