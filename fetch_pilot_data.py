"""Selectively read JazzSAMBA ZIP members over HTTP Range (CRC verified).

Example: python fetch_pilot_data.py --list
Then pass --pattern 'async/splits/*' or exact song-member globs. The compressed
download budget defaults to 512 MiB and is checked before extracting files.
"""
import argparse
import fnmatch
import io
from pathlib import Path
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
import threading
import os

URL = 'https://zenodo.org/api/records/22943963/files/JazzSAMBA-async.zip/content'
SIZE = 10762324672


class RangeReader(io.RawIOBase):
    def __init__(self, url, size, workers=1):
        import requests
        self.session = requests.Session()
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        retry = Retry(total=4,connect=4,status=4,backoff_factor=1,
                      status_forcelist=[429,500,502,503,504],respect_retry_after_header=True)
        self.session.mount("https://",HTTPAdapter(max_retries=retry))
        self.retry=retry;self.workers=workers;self.local=threading.local();self.sessions=[]
        self.pool=ThreadPoolExecutor(max_workers=workers) if workers>1 else None
        self.url, self.size, self.position = url, size, 0
        self.bytes_fetched = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else (self.position if whence == 1 else self.size)+offset
        if self.position < 0:
            raise ValueError('Negative seek')
        return self.position

    def read(self, count=-1):
        count = min(self.size-self.position, count if count >= 0 else self.size)
        if count <= 0:
            return b''
        tasks=[];offset=self.position;remaining=count
        while remaining:
            length=min(remaining,4*1024**2);tasks.append((offset,length));offset+=length;remaining-=length
        chunks=list(self.pool.map(self.fetch_chunk,tasks)) if self.pool and len(tasks)>1 else [self.fetch_chunk(x) for x in tasks]
        self.bytes_fetched+=sum(map(len,chunks));self.position+=count
        return b''.join(chunks)

    def fetch_chunk(self,task):
        import time,requests
        offset,length=task;end=offset+length-1
        session=self.session
        if self.pool and threading.current_thread() is not threading.main_thread():
            if not hasattr(self.local,'session'):
                from requests.adapters import HTTPAdapter
                self.local.session=requests.Session();self.local.session.mount('https://',HTTPAdapter(max_retries=self.retry))
                self.sessions.append(self.local.session)
            session=self.local.session
        for attempt in range(5):
                try:
                    response=session.get(self.url,headers={'Range':f'bytes={offset}-{end}'},
                                              timeout=(15,60),stream=True)
                    with response:
                        response.raise_for_status()
                        if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {offset}-{end}/{self.size}':
                            raise RuntimeError('Server did not honor exact range; refusing full archive download')
                        content=response.content
                    if len(content)!=length:raise IOError('Incomplete range body')
                    break
                except (requests.RequestException,IOError) as error:
                    if attempt==4:raise
                    print(f'Range retry {attempt+1}/4: bytes {offset}-{end}: {type(error).__name__}',flush=True)
                    time.sleep(min(8,2**attempt))
        return content

    def close(self):
        if self.pool:self.pool.shutdown(wait=True)
        for session in self.sessions:session.close()
        self.session.close()
        super().close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--pattern', action='append', default=[])
    parser.add_argument('--output', type=Path, default=Path('data/JazzSAMBA'))
    parser.add_argument('--budget-mib', type=float, default=512)
    parser.add_argument('--url', default=URL)
    parser.add_argument('--size', type=int, default=SIZE)
    parser.add_argument('--range-workers',type=int,default=4)
    args = parser.parse_args()
    with RangeReader(args.url, args.size,workers=args.range_workers) as remote, zipfile.ZipFile(remote) as archive:
        selected = [info for info in archive.infolist() if not info.is_dir() and
                    (not args.pattern or any(fnmatch.fnmatchcase(info.filename, p) for p in args.pattern))]
        if args.list:
            for info in selected:
                print(f'{info.compress_size}\t{info.file_size}\t{info.filename}')
            return
        if not args.pattern or not selected:
            parser.error('Supply matching --pattern values; use --list to inspect paths')
        if sum(x.compress_size for x in selected) > args.budget_mib*1024**2:
            parser.error('Selected members exceed compressed download budget')
        root = args.output.resolve()
        for info in selected:
            target = (root/info.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError('Unsafe archive member')
            if target.exists():
                if target.stat().st_size == info.file_size and zlib.crc32(target.read_bytes()) == info.CRC:
                    print('Verified existing:', info.filename, flush=True)
                    continue
                raise FileExistsError(f'Existing file differs from archive: {target}')
            contents = archive.read(info)  # zipfile validates member CRC
            target.parent.mkdir(parents=True, exist_ok=True)
            # Unique temporaries also make an old sequential downloader and a
            # new prefetcher safe if they meet on the same CRC-verified member.
            temporary = target.with_name(target.name+f'.partial.{os.getpid()}')
            temporary.write_bytes(contents)
            temporary.replace(target)
            print(info.filename, len(contents), flush=True)
        print('HTTP bytes fetched:', remote.bytes_fetched)


if __name__ == '__main__':
    main()
