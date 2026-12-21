#!/usr/bin/env python3
"""Little-endian .qloth v2 revision 1 packing and validation."""
from __future__ import annotations
import argparse
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable
import numpy as np

MAGIC = b'QLOTHV2\0'
VERSION = 2
HEADER_FMT = '<8sIIIIIIQQQQQQQQQ24s'
TENSOR_FMT = '<64sII4IIIQQI12s'
EXPERT_FMT = '<IIIIIIIIQQQQQQQQ32s'
FLAG_KEQV_FUSED, FLAG_EXPERT_INDEPENDENT, FLAG_W4A16_PACKED, FLAG_TIERED_KV_READY, FLAG_GGML_PASSTHROUGH = (1, 2, 4, 8, 16)
DTYPE_F32, DTYPE_F16, DTYPE_BF16, DTYPE_W4A16, DTYPE_GGML_PASSTHROUGH = range(5)
U64 = (1 << 64) - 1

def align(n, a):
    if n < 0 or n > U64 - (a - 1): raise ValueError('integer overflow')
    return (n + a - 1) & -a

def mul(a, b):
    if a < 0 or b < 0 or a * b > U64: raise ValueError('integer overflow')
    return a * b

def add(a, b):
    if a < 0 or b < 0 or a + b > U64: raise ValueError('integer overflow')
    return a + b

def w4a16_nbytes(rows, cols, group_size):
    if not (0 < rows <= 0xffffffff and 0 < cols <= 0xffffffff and group_size in (64, 128)): raise ValueError('invalid W4A16 shape or group')
    p = align(cols, group_size)
    if p > 0xffffffff: raise ValueError('padded columns overflow')
    return add(add(align(mul(rows, p) // 2, 64), align(mul(mul(rows, p // group_size), 2), 64)), mul(mul(rows, p // group_size), 2))

def quantize_w4a16(w, group_size):
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 2 or not np.isfinite(w).all(): raise ValueError('expected finite 2D weights')
    r, c = w.shape
    n = w4a16_nbytes(r, c, group_size)
    p = align(c, group_size); ng = p // group_size
    q = np.zeros((r, p), dtype=np.uint8)
    scales = np.empty((r, ng), dtype='<f2'); zeros = np.empty_like(scales)
    for g in range(ng):
        a, b = g * group_size, min((g + 1) * group_size, c)
        x = w[:, a:b]; lo = x.min(axis=1); hi = x.max(axis=1)
        with np.errstate(over='ignore', invalid='ignore'):
            z = lo.astype('<f2'); s = ((hi - lo) / np.float32(15)).astype('<f2')
        if not np.isfinite(z).all() or not np.isfinite(s).all(): raise ValueError('half precision overflow')
        zeros[:, g] = z; scales[:, g] = s
        nonzero = s != 0
        q[nonzero, a:b] = np.clip(np.rint((x[nonzero] - z[nonzero, None].astype(np.float32)) / s[nonzero, None].astype(np.float32)), 0, 15).astype(np.uint8)
    packed = (q[:, ::2] | (q[:, 1::2] << 4)).tobytes()
    so = align(len(packed), 64); zo = so + align(scales.nbytes, 64)
    return packed + bytes(so-len(packed)) + scales.tobytes() + bytes(zo-so-scales.nbytes) + zeros.tobytes() if n else b''

def dequantize_w4a16(blob, rows, cols, group_size):
    n = w4a16_nbytes(rows, cols, group_size)
    if len(blob) != n: raise ValueError('incorrect W4A16 length')
    p = align(cols, group_size); ng = p // group_size; pb = rows*p//2; so = align(pb, 64); sb = rows*ng*2; zo = so+align(sb, 64)
    if any(blob[pb:so]) or any(blob[so+sb:zo]): raise ValueError('nonzero W4A16 padding')
    x = np.frombuffer(blob, np.uint8, count=pb).reshape(rows, p//2)
    q = np.empty((rows, p), np.uint8); q[:, ::2] = x & 15; q[:, 1::2] = x >> 4
    if np.any(q[:, cols:]): raise ValueError('nonzero tail')
    s = np.frombuffer(blob, '<f2', count=rows*ng, offset=so).astype(np.float32).reshape(rows, ng)
    z = np.frombuffer(blob, '<f2', count=rows*ng, offset=zo).astype(np.float32).reshape(rows, ng)
    return (q.astype(np.float32) * np.repeat(s, group_size, axis=1) + np.repeat(z, group_size, axis=1))[:, :cols]

@dataclass
class TensorSpec:
    name: str
    dtype: int
    shape: tuple[int, ...]
    group_size: int = 0
    aux: int = 0
    produce: Callable[[], bytes | Iterable[bytes]] = lambda: b''

@dataclass
class ExpertSpec:
    layer_id: int
    expert_id: int
    hidden: int
    ffn: int
    group_size: int
    produce_gate: Callable[[], bytes | Iterable[bytes]]
    produce_up: Callable[[], bytes | Iterable[bytes]]
    produce_down: Callable[[], bytes | Iterable[bytes]]

def tensor_info(dtype, shape, group, aux):
    if not 1 <= len(shape) <= 4 or any(not isinstance(x, int) or not 0 < x <= 0xffffffff for x in shape): raise ValueError('invalid shape')
    count = 1
    for x in shape: count = mul(count, x)
    if dtype == 3:
        if len(shape) != 2 or aux: raise ValueError('invalid W4A16')
        return align(shape[-1], group) if group in (64,128) else (_ for _ in ()).throw(ValueError('invalid group')), w4a16_nbytes(*shape, group)
    if dtype == 4:
        if group != 256 or aux not in (16,17,22) or shape[-1] % 256: raise ValueError('invalid GGML')
        return shape[-1], mul(count//256, {16:66,17:74,22:82}[aux])
    if dtype not in (0,1,2) or group or aux: raise ValueError('invalid dtype')
    return shape[-1], mul(count, 4 if dtype == 0 else 2)

def expert_info(e):
    if not (0 <= e.layer_id <= 0xffffffff and 0 <= e.expert_id <= 0xffffffff): raise ValueError('invalid expert identity')
    g = w4a16_nbytes(e.ffn,e.hidden,e.group_size); d = w4a16_nbytes(e.hidden,e.ffn,e.group_size)
    u = align(g,256); dn = align(add(u,g),256)
    return (align(e.hidden,e.group_size),align(e.ffn,e.group_size),0,g,u,g,dn,d,add(dn,d))

def content_flags(tensors, experts):
    return (2 if experts else 0) | (4 if experts or any(t.dtype == 3 for t in tensors) else 0) | (16 if any(t.dtype == 4 for t in tensors) else 0)

def write_qloth(path, meta, tensors, experts, flags):
    if flags & ~31 or flags & 22 != content_flags(tensors, experts): raise ValueError('inconsistent flags')
    if flags & 1 and not (meta.get('attention_k_eq_v') is True): raise ValueError('unvalidated KEQV')
    if flags & 8 and not (flags & 1 and meta.get('global_head_dim') == 512 and meta.get('rotary_dim') == 128): raise ValueError('invalid tiered KV')
    mb = json.dumps(meta, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf8')
    if not mb or b'\0' in mb: raise ValueError('invalid metadata')
    tt = align(128+len(mb),64); et = align(tt+128*len(tensors),64) if experts else 0
    po = align((et+128*len(experts)) if experts else (tt+128*len(tensors)),256); cur = po
    trows=[]; erows=[]; jobs=[]; names=set()
    for t in tensors:
        name=t.name.encode('utf8')
        if not name or len(name)>63 or b'\0' in name or name in names: raise ValueError('invalid name')
        names.add(name); p,n=tensor_info(t.dtype,t.shape,t.group_size,t.aux); cur=align(cur,256)
        trows.append(struct.pack(TENSOR_FMT,name,t.dtype,len(t.shape),*(list(t.shape)+[0]*(4-len(t.shape))),t.group_size,p,cur,n,t.aux,bytes(12)))
        jobs.append((cur,n,t.produce)); cur=add(cur,n)
    last=None
    for e in experts:
        key=(e.layer_id,e.expert_id)
        if last is not None and key<=last: raise ValueError('experts not strictly sorted')
        last=key; hp,fp,go,gb,uo,ub,do,db,extent=expert_info(e); cur=align(cur,256)
        erows.append(struct.pack(EXPERT_FMT,e.layer_id,e.expert_id,3,e.group_size,e.hidden,e.ffn,hp,fp,cur,extent,go,gb,uo,ub,do,db,bytes(32)))
        jobs.extend(((cur+go,gb,e.produce_gate),(cur+uo,ub,e.produce_up),(cur+do,db,e.produce_down))); cur=add(cur,extent)
    header=struct.pack(HEADER_FMT,MAGIC,2,1,flags,128,128,128,cur,128,len(mb),tt,len(tensors),et,len(experts),po,cur-po,bytes(24))
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    def pad(f,pos):
        gap=pos-f.tell()
        if gap<0: raise ValueError('overlapping write')
        while gap: n=min(gap,65536); f.write(bytes(n)); gap-=n
    with path.open('wb') as f:
        f.write(header); f.write(mb); pad(f,tt)
        for row in trows: f.write(row)
        if experts:
            pad(f,et)
            for row in erows: f.write(row)
        for off,n,producer in jobs:
            pad(f,off); result=producer(); chunks=(result,) if isinstance(result,(bytes,bytearray,memoryview)) else result
            written=0
            for chunk in chunks:
                written += len(chunk)
                if written>n: raise ValueError('producer length mismatch')
                f.write(chunk)
            if written!=n: raise ValueError('producer length mismatch')
        pad(f,cur)
    return dict(path=str(path),bytes=cur,tensors=len(tensors),experts=len(experts),flags=flags)

@dataclass
class QlothIndex:
    header: dict
    meta: dict
    tensors: list
    experts: list


def read_qloth(path):
    with open(path,'rb') as f:
        f.seek(0,2); size=f.tell(); f.seek(0); h=f.read(128)
        if len(h)!=128: raise ValueError('short header')
        magic,ver,rev,flags,hs,ts,es,fs,mo,ms,tt,tc,et,ec,po,ps,res=struct.unpack(HEADER_FMT,h)
        if magic!=MAGIC or (ver,rev,hs,ts,es)!=(2,1,128,128,128) or any(res) or flags & ~31 or fs!=size: raise ValueError('invalid header')
        tend=add(tt,mul(tc,128)); eend=add(et,mul(ec,128)) if ec else tend
        if mo!=128 or not ms or add(mo,ms)>tt or tt%64 or (ec and (et%64 or et<tend)) or (not ec and et!=0) or po%256 or eend>po or add(po,ps)!=size: raise ValueError('invalid regions')
        f.seek(mo); mb=f.read(ms)
        if len(mb)!=ms or b'\0' in mb: raise ValueError('invalid metadata')
        meta=json.loads(mb.decode('utf8')); f.seek(tt); tb=f.read(tc*128)
        if len(tb)!=tc*128: raise ValueError('short tensor table')
        f.seek(et if ec else 0); eb=f.read(ec*128)
        if len(eb)!=ec*128: raise ValueError('short expert table')
        tensors=[]; experts=[]; ranges=[]; names=set()
        for i in range(tc):
            row=struct.unpack_from(TENSOR_FMT,tb,i*128); raw,dtype,ndim,*v=row
            if b'\0' not in raw: raise ValueError('unterminated name')
            name,pad=raw.split(b'\0',1)
            if not name or any(pad) or name in names: raise ValueError('invalid name')
            name=name.decode('utf8'); names.add(name.encode('utf8'))
            shape=v[:4]; group,padded,off,n,aux,res=v[4:]
            if not 1<=ndim<=4 or any(shape[ndim:]): raise ValueError('invalid shape')
            shape=tuple(shape[:ndim]); expected_p,expected_n=tensor_info(dtype,shape,group,aux)
            if any(res) or padded!=expected_p or n!=expected_n or off%256 or off<po or add(off,n)>size: raise ValueError('invalid tensor')
            t=TensorSpec(name,dtype,shape,group,aux); t.offset=off; t.nbytes=n; t.padded_cols=padded; tensors.append(t); ranges.append((off,off+n))
        last=None
        for i in range(ec):
            row=struct.unpack_from(EXPERT_FMT,eb,i*128); layer,eid,dtype,g,hidden,ffn,hp,fp,off,n,go,gb,uo,ub,do,db,res=row
            e=ExpertSpec(layer,eid,hidden,ffn,g,None,None,None); vals=expert_info(e)
            if dtype!=3 or any(res) or (hp,fp,go,gb,uo,ub,do,db,n)!=vals or off%256 or off<po or add(off,n)>size or (last is not None and (layer,eid)<=last): raise ValueError('invalid expert')
            last=(layer,eid); e.extent_offset=off; e.extent_bytes=n; e.gate_off=go; e.gate_bytes=gb; e.up_off=uo; e.up_bytes=ub; e.down_off=do; e.down_bytes=db; experts.append(e); ranges.append((off,off+n))
        ranges.sort()
        gaps = [(add(mo,ms),tt), (tend,et if ec else po)]
        if ec: gaps.append((eend,po))
        cursor = po
        for start, end in ranges:
            if start >= cursor: gaps.append((cursor,start))
            cursor = max(cursor,end)
        gaps.append((cursor,size))
        for e in experts:
            gaps.extend(((e.extent_offset+e.gate_bytes,e.extent_offset+e.up_off), (e.extent_offset+e.up_off+e.up_bytes,e.extent_offset+e.down_off)))
        for start,end in gaps:
            f.seek(start)
            while start < end:
                chunk=f.read(min(end-start,65536))
                if not chunk or any(chunk): raise ValueError('nonzero or truncated gap')
                start += len(chunk)
        if any(a[1]>b[0] for a,b in zip(ranges,ranges[1:])) or flags & 22 != content_flags(tensors,experts): raise ValueError('overlap or flags')
        def validate_w4(off, rows, cols, group):
            padded=align(cols,group); pb=rows*padded//2; so=align(pb,64); sb=rows*(padded//group)*2; zo=so+align(sb,64)
            for start,end in ((off+pb,off+so),(off+so+sb,off+zo)):
                f.seek(start)
                if any(f.read(end-start)): raise ValueError('nonzero quant padding')
            if cols != padded:
                for row in range(rows):
                    f.seek(off+row*padded//2+cols//2); tail=f.read((padded+1)//2-cols//2)
                    if (cols%2 and tail[0]&0xf0) or any(tail[(cols%2):]): raise ValueError('nonzero quant tail')
        for t in tensors:
            if t.dtype==3: validate_w4(t.offset,*t.shape,t.group_size)
        for e in experts:
            validate_w4(e.extent_offset+e.gate_off,e.ffn,e.hidden,e.group_size)
            validate_w4(e.extent_offset+e.up_off,e.ffn,e.hidden,e.group_size)
            validate_w4(e.extent_offset+e.down_off,e.hidden,e.ffn,e.group_size)
        return QlothIndex(dict(flags=flags,file_size=fs,meta_json_offset=mo,meta_json_size=ms,tensor_table_offset=tt,tensor_count=tc,expert_table_offset=et,expert_count=ec,payload_offset=po,payload_size=ps,version=ver,packing_revision=rev),meta,tensors,experts)

def make_synthetic_test_model(path):
    rng=np.random.default_rng(42)
    def weight(shape): return rng.normal(0,0.04,shape).astype(np.float32)
    tensors=[]
    for name,g in [('dense.g128',128),('dense.g64',64)]:
        w=weight((3,2112)); w[0,:128]=0.125; w[1,:]=0.25
        tensors.append(TensorSpec(name,3,w.shape,g,0,lambda w=w,g=g:quantize_w4a16(w,g)))
    tensors += [TensorSpec('norm',1,(4,),produce=lambda:np.array([1,2,3,4],dtype='<f2').tobytes()), TensorSpec('bf16',2,(2,),produce=lambda:b'\x80\x3f\x00\x40')]
    gate=weight((704,256)); up=weight((704,256)); down=weight((256,704))
    experts=[ExpertSpec(0,0,256,704,128,lambda:quantize_w4a16(gate,128),lambda:quantize_w4a16(up,128),lambda:quantize_w4a16(down,128))]
    return write_qloth(path,{'packing_revision':1,'attention_k_eq_v':False,'global_head_dim':512,'rotary_dim':128},tensors,experts,6)

def make_fixture(path):
    """Generate the deterministic small cross-language fixture and return its weights."""
    w=np.random.default_rng(42).uniform(0,15,(2,65)).astype(np.float32); w[0,:]=0.25; w[1,0]=0; w[1,1]=15; w[1,64]=0.5
    b=quantize_w4a16(w,64)
    gate=quantize_w4a16(np.full((65,64),0.25,np.float32),64)
    down=quantize_w4a16(np.full((64,65),-0.5,np.float32),64)
    experts=[ExpertSpec(layer,eid,64,65,64,lambda:gate,lambda:gate,lambda:down) for layer,eid in ((2,3),(2,4),(3,0),(3,1))]
    tensors=[TensorSpec('fixture',3,w.shape,64,0,lambda:b)]
    for cols in (704,2112):
        weights=np.full((2,cols),0.25,np.float32); packed=quantize_w4a16(weights,128)
        tensors.append(TensorSpec(f'fixture.{cols}',3,weights.shape,128,0,lambda packed=packed:packed))
    write_qloth(path,{'packing_revision':1},tensors,experts,6)
    return w, dequantize_w4a16(b,*w.shape,64)

def main():
    ap=argparse.ArgumentParser()
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--synthetic',action='store_true')
    mode.add_argument('--hf-dir',type=Path)
    mode.add_argument('--iq2-gguf',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--group-size',type=int,choices=(64,128),default=128)
    ap.add_argument('--max-layers',type=int)
    ap.add_argument('--allow-unknown',action='store_true')
    ap.add_argument('--iq2-skip-other',action='store_true')
    args=ap.parse_args()
    if args.synthetic: result=make_synthetic_test_model(args.out)
    elif args.hf_dir:
        from qloth_hf_import import import_hf
        result=import_hf(args.hf_dir,args.out,args.group_size,args.max_layers,args.allow_unknown)
    else:
        from qloth_gguf_passthrough import import_gguf
        result=import_gguf(args.iq2_gguf,args.out,args.iq2_skip_other)
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
