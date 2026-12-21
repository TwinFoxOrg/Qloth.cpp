#!/usr/bin/env python3
"""Read GGUF v3 tensor descriptors and stream supported payloads into .qloth."""
import argparse
import json
import struct
from pathlib import Path
import pack_qloth as p

_TYPES = {0:'B', 1:'b', 2:'H', 3:'h', 4:'I', 5:'i', 6:'f', 7:'?', 10:'Q', 11:'q', 12:'d'}

class Reader:
    def __init__(self, f, size): self.f, self.size = f, size
    def read(self, n):
        if n < 0 or n > self.size - self.f.tell(): raise ValueError('truncated GGUF')
        b = self.f.read(n)
        if len(b) != n: raise ValueError('truncated GGUF')
        return b
    def number(self, fmt): return struct.unpack('<'+fmt, self.read(struct.calcsize(fmt)))[0]
    def string(self):
        n = self.number('Q')
        if n > 100_000_000: raise ValueError('GGUF string too large')
        return self.read(n).decode('utf-8')
    def value(self, typ, depth=0):
        if depth > 8: raise ValueError('nested GGUF array too deep')
        if typ in _TYPES: return self.number(_TYPES[typ])
        if typ == 8: return self.string()
        if typ == 9:
            subtype, count = self.number('I'), self.number('Q')
            if count > self.size: raise ValueError('GGUF array too large')
            return [self.value(subtype, depth+1) for _ in range(count)]
        raise ValueError(f'unknown GGUF value type {typ}')

def import_gguf(path, out, skip_other=False):
    path = Path(path); size = path.stat().st_size
    with path.open('rb') as f:
        r = Reader(f, size)
        if r.read(4) != b'GGUF' or r.number('I') != 3: raise ValueError('expected GGUF v3')
        nt, nk = r.number('Q'), r.number('Q')
        if nt > size//24 or nk > size//12: raise ValueError('GGUF count exceeds file')
        kv = {}
        for _ in range(nk):
            key = r.string()
            if key in kv: raise ValueError('duplicate GGUF key')
            kv[key] = r.value(r.number('I'))
        infos=[]; names=set()
        for _ in range(nt):
            name=r.string(); dims=r.number('I')
            if not name or name in names or not 1 <= dims <= 4: raise ValueError('invalid GGUF tensor name or dimensions')
            names.add(name); shape=tuple(reversed([r.number('Q') for _ in range(dims)]))
            if any(not 0 < x <= 0xffffffff for x in shape): raise ValueError(f'{name}: invalid shape')
            typ, off = r.number('I'), r.number('Q'); infos.append((name,shape,typ,off))
        alignment=kv.get('general.alignment',32)
        if type(alignment) is not int or alignment <= 0 or alignment & (alignment-1): raise ValueError('invalid GGUF alignment')
        data=p.align(f.tell(),alignment)
        if data > size: raise ValueError('truncated GGUF data')
    tensors=[]; ranges=[]; skipped=0
    for name,shape,typ,off in infos:
        if off % alignment: raise ValueError(f'{name}: unaligned GGUF offset')
        if typ in (16,17,22): dtype,group,aux=4,256,typ
        elif typ in (0,1): dtype,group,aux=typ,0,0
        elif skip_other: skipped+=1; continue
        else: raise ValueError(f'{name}: unsupported GGML type {typ}')
        _, n=p.tensor_info(dtype,shape,group,aux); start=data+off
        if start > size or n > size-start: raise ValueError(f'{name}: tensor outside GGUF')
        ranges.append((start,start+n))
        def chunks(start=start,n=n):
            with path.open('rb') as f:
                f.seek(start); left=n
                while left:
                    b=f.read(min(left,1024*1024))
                    if not b: raise ValueError('truncated GGUF payload')
                    left-=len(b); yield b
        tensors.append(p.TensorSpec(name,dtype,shape,group,aux,chunks))
    ranges.sort()
    if any(a[1]>b[0] for a,b in zip(ranges,ranges[1:])): raise ValueError('overlapping GGUF tensors')
    meta={'packing_revision':1,'source':'gguf','skipped_tensors':skipped,
          'gguf_metadata':{k:str(kv[k]) for k in ('general.architecture','general.name','general.file_type') if k in kv}}
    return p.write_qloth(out,meta,tensors,[],p.content_flags(tensors,[]))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('path'); ap.add_argument('--out',required=True); ap.add_argument('--iq2-skip-other',action='store_true'); a=ap.parse_args()
    print(json.dumps(import_gguf(a.path,a.out,a.iq2_skip_other),indent=2))
if __name__ == '__main__': main()
