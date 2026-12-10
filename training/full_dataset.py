"""Read overlapping windows lazily and cache codec IDs, never duplicate PCM."""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch


class FullDataset:
    def __init__(self,manifest,processor,encoder,cache,*,cache_label_version=None):
        self.rows=[json.loads(x) for x in Path(manifest).read_text().splitlines()]
        self.processor=processor;self.encoder=encoder;self.cache=Path(cache);self.cache.mkdir(parents=True,exist_ok=True)
        self.cache_label_version=cache_label_version

    def audio(self,row,seed_only=False):
        arrays=[]
        seconds=5 if seed_only else 15
        for path in row['source_stems']:
            with sf.SoundFile(path) as stream:
                assert stream.samplerate==row['sample_rate']
                stream.seek(row['start_sample']);array=stream.read(seconds*stream.samplerate,dtype='float32',always_2d=True)
                assert len(array)==seconds*stream.samplerate
                arrays.append(array.mean(1))
        audio=.5*(.5*(arrays[0]+arrays[1])+arrays[2])
        sr=row['sample_rate']
        if sr!=32000:
            gcd=math.gcd(sr,32000);audio=resample_poly(audio,32000//gcd,sr//gcd).astype('float32')
        assert len(audio)==seconds*32000 and np.isfinite(audio).all()
        return audio

    def codes(self,row):return self.codes_many([row])[0]

    def codes_many(self,rows):
        result=[None]*len(rows);missing=[]
        for index,row in enumerate(rows):
            cache_version=self.cache_label_version if self.cache_label_version is not None else row['label_version']
            key=hashlib.sha256((row['window_id']+'|isolated-seed-v1|'+cache_version).encode()).hexdigest()
            path=self.cache/(key+'.npz')
            if path.exists():
                with np.load(path,allow_pickle=False) as item:
                    assert str(item['window_id'])==row['window_id']
                    codes=item['codes'].astype('int64')
                assert codes.shape==(4,750) and codes.min()>=0 and codes.max()<2048
                result[index]=torch.from_numpy(codes)
            else:missing.append((index,row,path))
        # Bound codec convolution memory separately from the decoder batch.
        for begin in range(0,len(missing),8):
            group=missing[begin:begin+8]
            def encode(arrays):
                inputs=self.processor(audio=arrays,sampling_rate=32000,return_tensors='pt',padding=True)
                with torch.inference_mode():out=self.encoder.encode(inputs['input_values'].to('cuda',torch.bfloat16))
                assert out.audio_codes.shape[:3]==(1,len(group),4)
                return out.audio_codes[0].long().cpu().numpy()
            seed=encode([self.audio(row,seed_only=True) for _,row,_ in group])
            whole=encode([self.audio(row) for _,row,_ in group])
            assert seed.shape==(len(group),4,250) and whole.shape[-1]>=750
            for group_index,(index,row,path) in enumerate(group):
                codes=np.concatenate([seed[group_index],whole[group_index,:,250:750]],axis=1)
                temporary=path.with_suffix('.tmp')
                with temporary.open('wb') as stream:
                    np.savez_compressed(stream,codes=codes.astype('int16'),window_id=np.asarray(row['window_id']))
                temporary.replace(path);result[index]=torch.from_numpy(codes)
        return torch.stack(result)

    def weights(self,row):
        with np.load(row['labels_path'],allow_pickle=False) as item:
            assert str(item['label_version'])==row['label_version']
            assert str(item['window_id'])==row['window_id']
            weights=item['codec_loss_weight'].astype('float32')
        assert weights.shape==(500,) and np.isfinite(weights).all() and weights.min()>=1
        return torch.from_numpy(weights)


def prompt_for(row):
    genre=row['genre'].replace('_',' ')
    return f'Instrumental {genre} jazz rhythm section, acoustic double bass and jazz drum kit only. No vocals.'
