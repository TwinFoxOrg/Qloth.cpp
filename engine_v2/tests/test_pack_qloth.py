import importlib.util
import pathlib
import shutil
import struct
import subprocess
import sys
import numpy as np
import pytest
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import pack_qloth as p

def test_abi_and_fixture(tmp_path):
    assert struct.calcsize(p.HEADER_FMT) == struct.calcsize(p.TENSOR_FMT) == struct.calcsize(p.EXPERT_FMT) == 128
    path = tmp_path/'fixture.qloth'; w,d=p.make_fixture(path)
    assert path.read_bytes() == (ROOT/'tests/fixtures/tiny.qloth').read_bytes()
    idx=p.read_qloth(path); assert idx.header['packing_revision']==1 and idx.tensors[0].shape == (2,65)
    assert np.array_equal(w[0,:64],d[0,:64])

@pytest.mark.parametrize('cols,g',[(704,64),(704,128),(2112,64),(2112,128)])
def test_quant(cols,g):
    w=np.random.default_rng(12).uniform(-1,1,(3,cols)).astype(np.float32);w[0,:]=0.25
    b=p.quantize_w4a16(w,g);d=p.dequantize_w4a16(b,3,cols,g)
    assert len(b)==p.w4a16_nbytes(3,cols,g)
    assert np.array_equal(d[0],w[0])
    assert np.max(np.abs(d-w)) < 0.08
    if cols%g:
        x=bytearray(b);x[cols//2]|=0xf0 if cols%2 else 1
        with pytest.raises(ValueError):p.dequantize_w4a16(x,3,cols,g)

def test_bad_specs(tmp_path):
    with pytest.raises(ValueError): p.write_qloth(tmp_path/'x',{},[p.TensorSpec('x',1,(4,),produce=lambda:b'x')],[],0)
    with pytest.raises(ValueError): p.write_qloth(tmp_path/'x',{},[p.TensorSpec('',1,(4,))],[],0)
    with pytest.raises(ValueError): p.quantize_w4a16(np.array([[np.nan]],np.float32),64)

def test_mutations(tmp_path):
    path=tmp_path/'f';p.make_fixture(path);raw=path.read_bytes();tt=struct.unpack_from('<Q',raw,56)[0]
    for offset,value in [(0,255),(8,3),(12,2),(16,128),(16,0),(20,0),(24,0),(28,0),(32,0),(56,1),(64,255),(104,1),(tt,0),(tt+63,1),(tt+64,99),(tt+68,0),(tt+68,5),(tt+88,1),(tt+92,1),(tt+96,1),(tt+104,1),(tt+112,1),(tt+116,1)]:
        b=bytearray(raw);b[offset]=value if value != b[offset] else value ^ 0xff;path.write_bytes(b)
        with pytest.raises((ValueError,UnicodeError)):p.read_qloth(path)
    path.write_bytes(raw[:127])
    with pytest.raises(ValueError):p.read_qloth(path)

def test_cpp_parity(tmp_path):
    if not shutil.which('g++'): pytest.skip('g++ unavailable')
    exe=tmp_path/'decode';subprocess.run(['g++','-std=c++20','-O1','-I'+str(ROOT/'include'),str(ROOT/'tests/qloth_decode_cli.cpp'),'-o',str(exe)],check=True)
    path=tmp_path/'synthetic';p.make_synthetic_test_model(path);idx=p.read_qloth(path);raw=path.read_bytes()
    for t in idx.tensors:
        if t.dtype!=3: continue
        actual=np.frombuffer(subprocess.check_output([str(exe),str(path),t.name]),'<f4').reshape(t.shape)
        np.testing.assert_allclose(actual,p.dequantize_w4a16(raw[t.offset:t.offset+t.nbytes],*t.shape,t.group_size),atol=1e-6,rtol=0)
    for e in idx.experts:
        for part in ('gate','up','down'):
            off=e.extent_offset+getattr(e,part+'_off');n=getattr(e,part+'_bytes'); shape=(e.hidden,e.ffn) if part=='down' else (e.ffn,e.hidden)
            actual=np.frombuffer(subprocess.check_output([str(exe),str(path),'--expert',str(e.layer_id),str(e.expert_id),part]),'<f4').reshape(shape)
            np.testing.assert_allclose(actual,p.dequantize_w4a16(raw[off:off+n],*shape,e.group_size),atol=1e-6,rtol=0)

def test_structural_mutations(tmp_path):
    path=tmp_path/'f'; p.make_fixture(path); original=path.read_bytes(); h=list(struct.unpack_from(p.HEADER_FMT,original)); tt,et=h[10],h[12]
    t0=list(struct.unpack_from(p.TENSOR_FMT,original,tt)); t1=list(struct.unpack_from(p.TENSOR_FMT,original,tt+128)); e0=list(struct.unpack_from(p.EXPERT_FMT,original,et)); e1=list(struct.unpack_from(p.EXPERT_FMT,original,et+128))
    cases=[]
    def tensor(row,index):
        b=bytearray(original); struct.pack_into(p.TENSOR_FMT,b,tt+index*128,*row); cases.append(b)
    def expert(row,index):
        b=bytearray(original); struct.pack_into(p.EXPERT_FMT,b,et+index*128,*row); cases.append(b)
    def header(row):
        b=bytearray(original); struct.pack_into(p.HEADER_FMT,b,0,*row); cases.append(b)
    x=t1.copy(); x[0]=t0[0]; tensor(x,1)
    x=t1.copy(); x[9]=t0[9]; tensor(x,1)
    x=t0.copy(); x[9]=e0[8]; tensor(x,0)
    x=t0.copy(); x[9]+=1; tensor(x,0)
    x=t0.copy(); x[9]=h[7]; tensor(x,0)
    x=e1.copy(); x[0:2]=e0[0:2]; expert(x,1)
    x=e1.copy(); x[0:2]=[0,0]; expert(x,1)
    for i,v in [(10,h[10]+1),(11,(1<<64)-1),(13,(1<<64)-1),(11,100),(13,1000),(7,h[7]-1)]:
        x=h.copy(); x[i]=v; header(x)
    b=bytearray(original); b[h[8]+h[9]]=1; cases.append(b)
    b=bytearray(original); b[t0[9]+32]|=0xf0; cases.append(b)
    cases.append(original+b'\0')
    for b in cases:
        path.write_bytes(b)
        with pytest.raises((ValueError,UnicodeError)): p.read_qloth(path)
