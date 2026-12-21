import json
import struct
import subprocess
import shutil
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import pack_qloth as p
import qloth_hf_import as hf
import qloth_gguf_passthrough as gg

def save_shard(path, entries):
    header={}; payload=bytearray()
    for name,(dtype,shape,data) in entries.items():
        start=len(payload); payload.extend(data)
        header[name]={'dtype':dtype,'shape':list(shape),'data_offsets':[start,len(payload)]}
    h=json.dumps(header,separators=(',',':')).encode()
    path.write_bytes(struct.pack('<Q',len(h))+h+payload)

def make_hf(path, full_v=False):
    c={'model_type':'gemma4_text','hidden_size':64,'intermediate_size':2112,'moe_intermediate_size':704,'num_experts':4,'top_k_experts':1,'num_hidden_layers':2,'num_attention_heads':1,'num_key_value_heads':1,'num_global_key_value_heads':1,'head_dim':64,'global_head_dim':512,'layer_types':['sliding_attention','full_attention'],'attention_k_eq_v':True,'rope_parameters':{'full_attention':{'partial_rotary_factor':.25}},'vocab_size':16,'tie_word_embeddings':True,'enable_moe_block':True}
    (path/'config.json').write_text(json.dumps({'text_config':c})); rng=np.random.default_rng(12); entries={}; originals={}
    def add(n,shape,dtype='F32'):
        name=hf.PREFIX+n; x=rng.normal(0,.1,shape).astype('<f4'); originals[name]=x
        data=(x.view('<u4')>>16).astype('<u2').tobytes() if dtype=='BF16' else x.tobytes(); entries[name]=(dtype,shape,data)
    add('embed_tokens.weight',(16,64),'BF16'); add('norm.weight',(64,))
    for i in range(2):
        d=64 if i==0 else 512
        for x,shape in {'q':(d,64),'k':(d,64),'o':(64,d)}.items(): add(f'layers.{i}.self_attn.{x}_proj.weight',shape)
        if i==0 or full_v: add(f'layers.{i}.self_attn.v_proj.weight',(d,64))
        for x,shape in {'gate':(2112,64),'up':(2112,64),'down':(64,2112)}.items(): add(f'layers.{i}.mlp.{x}_proj.weight',shape)
        # Use a non-ambiguous expert orientation.
    for i in range(2):
        add(f'layers.{i}.experts.gate_up_proj',(4,1408,64) if i==0 else (4,64,1408))
        add(f'layers.{i}.experts.down_proj',(4,64,704) if i==0 else (4,704,64))
    items=list(entries.items()); groups=[dict(items[::2]),dict(items[1::2])]; mapping={}
    for i,g in enumerate(groups):
        fn=f'model-{i}.safetensors'; save_shard(path/fn,g); mapping.update({k:fn for k in g})
    (path/'model.safetensors.index.json').write_text(json.dumps({'weight_map':mapping}))
    return originals

@pytest.mark.parametrize('group',[64,128])
def test_hf(tmp_path,group):
    original=make_hf(tmp_path); out=tmp_path/'out'; hf.import_hf(tmp_path,out,group); idx=p.read_qloth(out)
    assert idx.header['flags']==15 and [(e.layer_id,e.expert_id) for e in idx.experts]==[(i,j) for i in range(2) for j in range(4)]
    raw=out.read_bytes()
    exe=tmp_path/'decode'
    if shutil.which('g++'):
        subprocess.run(['g++','-std=c++20','-O1','-I'+str(ROOT/'include'),str(ROOT/'tests/qloth_decode_cli.cpp'),'-o',str(exe)],check=True)
    def check_block(blob, w, cpp_args):
        d=p.dequantize_w4a16(blob,*w.shape,group); rows,cols=w.shape; ng=p.align(cols,group)//group
        so=p.align(rows*ng*group//2,64); zo=so+p.align(rows*ng*2,64)
        scales=np.frombuffer(blob[so:so+rows*ng*2],'<f2').astype(np.float32).reshape(rows,ng)
        zeros=np.frombuffer(blob[zo:zo+rows*ng*2],'<f2').astype(np.float32).reshape(rows,ng)
        for g in range(ng):
            sl=slice(g*group,min((g+1)*group,cols)); lo=w[:,sl].min(axis=1)
            assert np.all(np.abs(d[:,sl]-w[:,sl]) <= (scales[:,g]/2+np.abs(zeros[:,g]-lo)+1e-6)[:,None])
        if exe.exists():
            cpp=np.frombuffer(subprocess.check_output([str(exe),str(out),*cpp_args]),'<f4').reshape(w.shape)
            np.testing.assert_array_equal(cpp,d)
    dense={f'blk.{i}.{q}':hf.PREFIX+f'layers.{i}.{h}' for i in range(2) for q,h in [('attn_q.weight','self_attn.q_proj.weight'),('attn_k.weight','self_attn.k_proj.weight'),('attn_output.weight','self_attn.o_proj.weight'),('ffn_gate.weight','mlp.gate_proj.weight'),('ffn_up.weight','mlp.up_proj.weight'),('ffn_down.weight','mlp.down_proj.weight')]}
    dense['blk.0.attn_v.weight']=hf.PREFIX+'layers.0.self_attn.v_proj.weight'  # full layer 1 has no v_proj (k_eq_v)
    seen=0
    for t in idx.tensors:
        if t.dtype!=p.DTYPE_W4A16: continue
        assert t.name in dense, t.name
        check_block(raw[t.offset:t.offset+t.nbytes], original[dense[t.name]], [t.name]); seen+=1
    assert seen==len(dense)
    for e in idx.experts:
        gu=original[hf.PREFIX+f'layers.{e.layer_id}.experts.gate_up_proj'][e.expert_id]; dn=original[hf.PREFIX+f'layers.{e.layer_id}.experts.down_proj'][e.expert_id]
        if e.layer_id: gu=gu.T; dn=dn.T
        for part,w in [('gate',gu[:704]),('up',gu[704:]),('down',dn)]:
            o=e.extent_offset+getattr(e,part+'_off'); n=getattr(e,part+'_bytes'); d=p.dequantize_w4a16(raw[o:o+n],*w.shape,group)
            cols=w.shape[1]; padded=p.align(cols,group); ng=padded//group
            so=p.align(w.shape[0]*padded//2,64); zo=so+p.align(w.shape[0]*ng*2,64)
            scales=np.frombuffer(raw[o+so:o+so+w.shape[0]*ng*2],'<f2').astype(np.float32).reshape(w.shape[0],ng)
            zeros=np.frombuffer(raw[o+zo:o+zo+w.shape[0]*ng*2],'<f2').astype(np.float32).reshape(w.shape[0],ng)
            for g in range(ng):
                sl=slice(g*group,min((g+1)*group,cols)); lo=w[:,sl].min(axis=1)
                assert np.all(np.abs(d[:,sl]-w[:,sl]) <= (scales[:,g]/2+np.abs(zeros[:,g]-lo)+1e-6)[:,None])
            if exe.exists():
                cpp=np.frombuffer(subprocess.check_output([str(exe),str(out),'--expert',str(e.layer_id),str(e.expert_id),part]),'<f4').reshape(w.shape)
                np.testing.assert_array_equal(cpp,d)

def test_flags_and_bad_shards(tmp_path):
    make_hf(tmp_path,True); out=tmp_path/'out'; hf.import_hf(tmp_path,out); assert not p.read_qloth(out).header['flags']&9
    index=json.loads((tmp_path/'model.safetensors.index.json').read_text()); index['weight_map']['missing']='model-0.safetensors'; (tmp_path/'model.safetensors.index.json').write_text(json.dumps(index))
    with pytest.raises(ValueError,match='missing'): hf.import_hf(tmp_path,out)
    for header,data in [({'x':{'dtype':'I64','shape':[1],'data_offsets':[0,8]}},bytes(8)),({'x':{'dtype':'F32','shape':[1],'data_offsets':[0,3]}},bytes(3)),({'x':{'dtype':'F32','shape':[1],'data_offsets':[0,4]},'y':{'dtype':'F32','shape':[1],'data_offsets':[0,4]}},bytes(4))]:
        b=json.dumps(header).encode(); path=tmp_path/'bad'; path.write_bytes(struct.pack('<Q',len(b))+b+data)
        with pytest.raises(ValueError): hf.shard(path)
    path.write_bytes(struct.pack('<Q',100_000_001))
    with pytest.raises(ValueError): hf.shard(path)

def string(s):
    b=s.encode(); return struct.pack('<Q',len(b))+b

def test_gguf(tmp_path):
    b=bytearray(b'GGUF'+struct.pack('<IQQ',3,3,2)); b+=string('general.name')+struct.pack('<I',8)+string('tiny'); b+=string('array')+struct.pack('<IIQII',9,4,2,7,8)
    values=[('a',(256,2),16,bytes(range(132))),('b',(256,),22,bytes(range(82))),('c',(2,),0,struct.pack('<ff',1,2))]; off=0
    for name,shape,typ,data in values:
        off=p.align(off,32); b+=string(name)+struct.pack('<I',len(shape))+struct.pack('<'+'Q'*len(shape),*shape)+struct.pack('<IQ',typ,off); off+=len(data)
    b.extend(bytes(p.align(len(b),32)-len(b))); start=len(b); off=0
    for _,_,_,data in values:
        off=p.align(off,32); b.extend(bytes(start+off-len(b))); b.extend(data); off+=len(data)
    path=tmp_path/'x.gguf'; path.write_bytes(b); out=tmp_path/'out'; gg.import_gguf(path,out); idx=p.read_qloth(out); raw=out.read_bytes()
    for t,(_,_,_,data) in zip(idx.tensors,values): assert raw[t.offset:t.offset+t.nbytes]==data
    # Rebuild the first tensor type in-place to exercise skip and rejection.
    bad=bytearray(b); marker=string('a')+struct.pack('<IQQ',2,256,2); offset=bad.index(marker)+len(marker); struct.pack_into('<I',bad,offset,2); path.write_bytes(bad)
    with pytest.raises(ValueError,match='unsupported'): gg.import_gguf(path,out)
    gg.import_gguf(path,out,True); assert len(p.read_qloth(out).tensors)==2
    path.write_bytes(b[:-1])
    with pytest.raises(ValueError): gg.import_gguf(path,out)


def test_shape_mismatch_is_fail_fast(tmp_path):
    make_hf(tmp_path)
    path=tmp_path/'model-0.safetensors'; size=struct.unpack('<Q',path.read_bytes()[:8])[0]; raw=path.read_bytes(); header=json.loads(raw[8:8+size]); name=next(k for k,v in header.items() if k.endswith('embed_tokens.weight')); header[name]['shape']=[8,128]
    h=json.dumps(header,separators=(',',':')).encode(); path.write_bytes(struct.pack('<Q',len(h))+h+raw[8+size:])
    out=tmp_path/'bad-output'
    with pytest.raises(ValueError,match='shape'): hf.import_hf(tmp_path,out)
    assert not out.exists()
