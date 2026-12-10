"""Fetch every preferred/alternate rhythm-section take across both protocols.

Uses original async stems, debleeded sync drum stems, recorded bass, captured
async drum MIDI and corpus AMT MIDI. Does not fetch piano/horns or full ZIPs.
"""
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
ARCHIVES=[
 ('JazzSAMBA-async.zip',10762324672,['async/splits/*','async/songs/*/*/drums_left.flac','async/songs/*/*/drums_right.flac','async/songs/*/*/bass.flac','async/songs/*/*/drums.mid','async/songs/*/*/annotations/bars.csv']),
 ('JazzSAMBA-async-derived.zip',1151210,['async/songs/*/*/*.mid']),
 ('JazzSAMBA-sync.zip',6027545598,['sync/splits/*','sync/songs/*/*/bass.flac','sync/songs/*/*/annotations/bars.csv']),
 ('JazzSAMBA-sync-derived.zip',5019785490,['sync/songs/*/*/drums_left.debleeded.derived.flac','sync/songs/*/*/drums_right.debleeded.derived.flac','sync/songs/*/*/*.mid']),
]

def main():
    for name,size,patterns in ARCHIVES:
        command=[sys.executable,str(ROOT/'fetch_pilot_data.py'),'--url',f'https://zenodo.org/api/records/22943963/files/{name}/content','--size',str(size),'--budget-mib','8192']
        for pattern in patterns:command+=['--pattern',pattern]
        subprocess.run(command,cwd=ROOT,check=True)

if __name__=='__main__':main()
