#!/usr/bin/env python3
"""Streaming Safetensors importer for Gemma 4 text weights."""
import argparse
import json
import math
import re
import struct
from pathlib import Path
import numpy as np
import pack_qloth as p

PREFIX='model.language_model.'
SIZES={'F32':4,'F16':2,'BF16':2}

def unique_object(pairs):
    result={}
    for k,v in pairs:
        if k in result: raise ValueError(f'duplicate JSON key {k}')
        result[k]=v
    return result

def config(path):
    c=json.loads(Path(path).read_text(),object_pairs_hook=unique_object)['text_config']
    for key in ('hidden_size','intermediate_size','num_hidden_layers','num_attention_heads','num_key_value_heads','num_global_key_value_heads','head_dim','global_head_dim','vocab_size'):
        if type(c.get(key)) is not int or c[key] <= 0: raise ValueError(f'invalid config {key}')
    for key in ('attention_k_eq_v','tie_word_embeddings','enable_moe_block'):
        if type(c.get(key)) is not bool: raise ValueError(f'invalid config {key}')
    if c['enable_moe_block']:
        for key in ('num_experts','top_k_experts','moe_intermediate_size'):
            if type(c.get(key)) is not int or c[key] <= 0: raise ValueError(f'invalid config {key}')
        if c['top_k_experts'] > c['num_experts']: raise ValueError('invalid top_k_experts')
    types=c.get('layer_types')
    if not isinstance(types,list) or len(types)!=c['num_hidden_layers'] or any(x not in ('sliding_attention','full_attention') for x in types): raise ValueError('invalid layer_types')
    try: factor=c['rope_parameters']['full_attention']['partial_rotary_factor']
    except (KeyError,TypeError): raise ValueError('missing partial_rotary_factor') from None
    if type(factor) not in (int,float) or not math.isfinite(factor) or not 0 <= factor <= 1: raise ValueError('invalid partial_rotary_factor')
    return c

def shard(path):
    path=Path(path); size=path.stat().st_size
    with path.open('rb') as f:
        b=f.read(8)
        if len(b)!=8: raise ValueError(f'{path}: short header')
        n=struct.unpack('<Q',b)[0]
        if n>100_000_000 or n>size-8: raise ValueError(f'{path}: invalid header length')
        h=json.loads(f.read(n),object_pairs_hook=unique_object)
    if not isinstance(h,dict): raise ValueError('invalid safetensors header')
    start=8+n; result={}; ranges=[]
    for name,info in h.items():
        if name=='__metadata__':
            if not isinstance(info,dict): raise ValueError('invalid metadata')
            continue
        if not isinstance(info,dict): raise ValueError(f'{name}: invalid descriptor')
        dtype=info.get('dtype'); shape=info.get('shape'); offsets=info.get('data_offsets')
        if dtype not in SIZES: raise ValueError(f'{name}: unsupported dtype {dtype}')
        if not isinstance(shape,list) or not shape or len(shape)>4 or any(type(x) is not int or not 0<x<=0xffffffff for x in shape): raise ValueError(f'{name}: invalid shape')
        if not isinstance(offsets,list) or len(offsets)!=2 or any(type(x) is not int for x in offsets): raise ValueError(f'{name}: invalid offsets')
        a,b=offsets
        if a<0 or b<a or b-a!=math.prod(shape)*SIZES[dtype] or b>size-start: raise ValueError(f'{name}: invalid byte range')
        result[name]=(path,dtype,tuple(shape),start+a,b-a); ranges.append((a,b,name))
    ranges.sort()
    if any(a[1]>b[0] for a,b in zip(ranges,ranges[1:])): raise ValueError('overlapping safetensors ranges')
    return result

def sources(directory):
    directory=Path(directory); index=directory/'model.safetensors.index.json'
    if index.exists():
        mapping=json.loads(index.read_text(),object_pairs_hook=unique_object)['weight_map']
        if not isinstance(mapping,dict) or any(not isinstance(k,str) or not isinstance(v,str) or Path(v).name!=v for k,v in mapping.items()): raise ValueError('invalid weight_map')
        all_sources={}
        for filename in sorted(set(mapping.values())):
            found=shard(directory/filename)
            if set(found)&set(all_sources): raise ValueError('tensor present in multiple shards')
            for name in found:
                if mapping.get(name)!=filename: raise ValueError(f'{name}: shard index mismatch')
            all_sources.update(found)
        if set(mapping)!=set(all_sources): raise ValueError(f'index tensor missing from shard: {next(iter(set(mapping)-set(all_sources)))}')
        return all_sources
    return shard(directory/'model.safetensors')

def read_raw(s, start=0, n=None):
    path,dtype,shape,off,size=s; n=size-start if n is None else n
    with path.open('rb') as f:
        f.seek(off+start); b=f.read(n)
        if len(b)!=n: raise ValueError('short tensor data')
        return b

def array(s, expert=None):
    path,dtype,shape,off,n=s
    if expert is None: b=read_raw(s); sh=shape
    else:
        n//=shape[0]; b=read_raw(s,expert*n,n); sh=shape[1:]
    if dtype=='BF16': return (np.frombuffer(b,'<u2').astype(np.uint32)<<16).view(np.float32).reshape(sh)
    return np.frombuffer(b,'<f4' if dtype=='F32' else '<f2').astype(np.float32).reshape(sh)

def chunks(s):
    path,_,_,off,n=s
    with path.open('rb') as f:
        f.seek(off)
        while n:
            b=f.read(min(n,1024*1024))
            if not b: raise ValueError('short tensor data')
            n-=len(b); yield b

def classify(name,c):
    h=c['hidden_size']; f=c['intermediate_size']; e=c.get('num_experts') or 0
    if name=='embed_tokens.weight': return 'token_embd.weight','embed',(c['vocab_size'],h)
    if name=='norm.weight': return 'output_norm.weight','norm',(h,)
    m=re.fullmatch(r'layers\.(\d+)\.(.+)',name)
    if not m: return None
    layer=int(m[1]); key=m[2]
    if layer>=c['num_hidden_layers']: raise ValueError(f'{name}: layer outside config')
    full=c['layer_types'][layer]=='full_attention'; d=c['global_head_dim'] if full else c['head_dim']; kv=c['num_global_key_value_heads'] if full else c['num_key_value_heads']; q=c['num_attention_heads']; base=f'blk.{layer}.'
    att={'q':(q*d,h),'k':(kv*d,h),'v':(kv*d,h),'o':(h,q*d)}
    for x,shape in att.items():
        if key==f'self_attn.{x}_proj.weight': return base+'attn_'+('output' if x=='o' else x)+'.weight','quant',shape
    for x in ('q','k'):
        if key==f'self_attn.{x}_norm.weight': return base+f'attn_{x}_norm.weight','keep',(d,)
    for x,shape in {'gate':(f,h),'up':(f,h),'down':(h,f)}.items():
        if key==f'mlp.{x}_proj.weight': return base+f'ffn_{x}.weight','quant',shape
    if key=='layer_scalar': return base+key,'norm',(1,)
    if re.fullmatch(r'(input_layernorm|post_attention_layernorm|pre_feedforward_layernorm(?:_2)?|post_feedforward_layernorm(?:_[12])?)\.weight',key): return base+key,'norm',(h,)
    if key=='router.proj.weight': return base+key,'norm',(e,h)
    if key=='router.scale': return base+key,'norm',(h,)
    if key=='router.per_expert_scale': return base+key,'norm',(e,)
    if key in ('experts.gate_up_proj','experts.down_proj'): return base+key,'expert',None
    return None

def import_hf(directory,out,group_size=128,max_layers=None,allow_unknown=False):
    c=config(Path(directory)/'config.json'); src=sources(directory); tensors=[]; experts=[]; pairs={}; skipped=0; quant=[]
    if max_layers is not None and (max_layers<=0 or max_layers>c['num_hidden_layers']): raise ValueError('invalid max_layers')
    limit=max_layers or c['num_hidden_layers']; names=set(src)
    required={PREFIX+'embed_tokens.weight',PREFIX+'norm.weight'}
    for i in range(c['num_hidden_layers']):
        required.update(PREFIX+f'layers.{i}.self_attn.{x}_proj.weight' for x in ('q','k','o'))
        if c['enable_moe_block']:
            required.update(PREFIX+f'layers.{i}.experts.{x}' for x in ('gate_up_proj','down_proj'))
    missing=required-names
    if missing: raise ValueError(f'missing required tensor: {sorted(missing)[0]}')
    for full,s in sorted(src.items()):
        if not full.startswith(PREFIX): skipped+=1; continue
        name=full[len(PREFIX):]; match=re.match(r'layers\.(\d+)\.',name)
        item=classify(name,c)
        if match and int(match[1])>=limit:
            if item is None and not allow_unknown: raise ValueError(f'unknown text tensor {full}')
            if item is not None and item[1]!='expert' and s[2]!=item[2]: raise ValueError(f'{full}: shape {s[2]} expected {item[2]}')
            if item is not None and item[1]=='expert':
                E=c.get('num_experts'); ff=c.get('moe_intermediate_size'); h=c['hidden_size']
                if not c['enable_moe_block']: raise ValueError(f'{full}: unexpected expert')
                shapes=[(E,2*ff,h),(E,h,2*ff)] if name.endswith('gate_up_proj') else [(E,h,ff),(E,ff,h)]
                if shapes.count(s[2])!=1: raise ValueError(f'{full}: invalid or ambiguous expert shape')
            skipped+=1; continue
        if item is None:
            if not allow_unknown: raise ValueError(f'unknown text tensor {full}')
            if len(full.encode())>63: raise ValueError(f'unknown tensor name too long: {full}')
            outname,kind,expected=full,'keep',s[2]
        else: outname,kind,expected=item
        if kind=='expert':
            if not c['enable_moe_block']: raise ValueError(f'{full}: unexpected expert')
            layer=int(match[1]); pairs.setdefault(layer,{})[name.rsplit('.',1)[-1]]=s; continue
        if s[2]!=expected: raise ValueError(f'{full}: shape {s[2]} expected {expected}')
        if kind=='embed' and s[1]!='BF16': raise ValueError(f'{full}: embedding must be BF16')
        if kind=='quant':
            def produce(s=s): return p.quantize_w4a16(array(s),group_size)
            tensors.append(p.TensorSpec(outname,3,s[2],group_size,0,produce)); quant.append((outname.split('.')[-2],lambda s=s:array(s)))
        elif kind=='norm' or (kind=='keep' and item is not None and s[1]=='BF16'): tensors.append(p.TensorSpec(outname,0,s[2],produce=lambda s=s:array(s).astype('<f4').tobytes()))
        else: tensors.append(p.TensorSpec(outname,{'F32':0,'F16':1,'BF16':2}[s[1]],s[2],produce=lambda s=s:chunks(s)))
    h=c['hidden_size']; ff=c.get('moe_intermediate_size'); E=c.get('num_experts')
    for layer,parts in sorted(pairs.items()):
        if set(parts)!={'gate_up_proj','down_proj'}: raise ValueError(f'layer {layer}: incomplete experts')
        gu,dn=parts['gate_up_proj'],parts['down_proj']; gs=[(E,2*ff,h),(E,h,2*ff)]; ds=[(E,h,ff),(E,ff,h)]
        if gs.count(gu[2])!=1 or ds.count(dn[2])!=1: raise ValueError(f'layer {layer}: invalid or ambiguous expert shape')
        gt=gu[2]==gs[1]; dt=dn[2]==ds[1]
        def part(s,i,kind,transpose):
            w=array(s,i); w=w.T if transpose else w
            if kind=='gate': w=w[:ff]
            if kind=='up': w=w[ff:]
            return p.quantize_w4a16(w,group_size)
        for i in range(E):
            experts.append(p.ExpertSpec(layer,i,h,ff,group_size,lambda s=gu,i=i,trans=gt:part(s,i,'gate',trans),lambda s=gu,i=i,trans=gt:part(s,i,'up',trans),lambda s=dn,i=i,trans=dt:part(s,i,'down',trans)))
            def expert_array(s,i,kind,trans):
                w=array(s,i); w=w.T if trans else w
                return w[:ff] if kind=='gate' else w[ff:] if kind=='up' else w
            for kind in ('gate','up'):
                quant.append(('expert_'+kind,lambda s=gu,i=i,kind=kind,trans=gt:expert_array(s,i,kind,trans)))
            quant.append(('expert_down',lambda s=dn,i=i,trans=dt:expert_array(s,i,'down',trans)))
    full_v=[i for i,t in enumerate(c['layer_types']) if t=='full_attention' and PREFIX+f'layers.{i}.self_attn.v_proj.weight' in names]
    fused=c['attention_k_eq_v'] and not full_v
    rotary=c['rope_parameters']['full_attention']['partial_rotary_factor']*c['global_head_dim']
    flags=p.content_flags(tensors,experts)|(1 if fused else 0)|(8 if fused and c['global_head_dim']==512 and rotary==128 else 0)
    stats={}
    for category,load in quant:
        weights=load(); blob=p.quantize_w4a16(weights,group_size)
        decoded=p.dequantize_w4a16(blob,*weights.shape,group_size)
        numerator=float(np.mean(np.square(decoded.astype(np.float64)-weights)))
        denominator=float(np.mean(np.square(weights.astype(np.float64))))
        rel=math.sqrt(numerator/denominator) if denominator else 0.0
        stats.setdefault(category,[]).append(rel)
    stats={k:{'mean_rel_rmse':sum(v)/len(v),'count':len(v)} for k,v in stats.items()}
    meta={k:c.get(k) for k in ('model_type','hidden_size','intermediate_size','moe_intermediate_size','num_experts','top_k_experts','num_hidden_layers','num_attention_heads','num_key_value_heads','num_global_key_value_heads','head_dim','global_head_dim','layer_types','attention_k_eq_v','vocab_size','tie_word_embeddings','enable_moe_block')}
    meta.update(packing_revision=1,source='hf',group_size=group_size,rotary_dim=rotary,partial_rotary_factor=c['rope_parameters']['full_attention']['partial_rotary_factor'],skipped_tensors=skipped,keqv_reason=('full layers with v_proj: '+str(full_v)) if full_v else ('config disables attention_k_eq_v' if not fused else 'validated'),quantization_stats=stats)
    return p.write_qloth(out,meta,tensors,experts,flags)

def validate_config(path, group_size=128):
    path=Path(path); c=config(path); index=path.parent/'model.safetensors.index.json'
    if index.exists():
        wm=json.loads(index.read_text(),object_pairs_hook=unique_object)['weight_map']
        names=sorted(x[len(PREFIX):] for x in wm if x.startswith(PREFIX)); source='index'
    else:
        names=['embed_tokens.weight','norm.weight']; source='config-only assumptions'
        for i in range(c['num_hidden_layers']):
            pre=f'layers.{i}.'
            names += [pre+x for x in ('input_layernorm.weight','post_attention_layernorm.weight','pre_feedforward_layernorm.weight','post_feedforward_layernorm.weight','layer_scalar','self_attn.q_norm.weight','self_attn.k_norm.weight','self_attn.q_proj.weight','self_attn.k_proj.weight','self_attn.o_proj.weight','mlp.gate_proj.weight','mlp.up_proj.weight','mlp.down_proj.weight')]
            if c['layer_types'][i]!='full_attention' or not c['attention_k_eq_v']: names.append(pre+'self_attn.v_proj.weight')
            if c['enable_moe_block']: names += [pre+'experts.gate_up_proj',pre+'experts.down_proj',pre+'router.proj.weight',pre+'router.scale',pre+'router.per_expert_scale']
    specs=[]; layers=set()
    for name in names:
        item=classify(name,c)
        if item is None: raise ValueError(f'unknown indexed text tensor: {name}')
        _,kind,shape=item
        if kind=='expert': layers.add(int(name.split('.')[1])); continue
        dtype=3 if kind=='quant' else 2 if kind in ('embed','keep') else 0
        specs.append(p.tensor_info(dtype,shape,group_size if dtype==3 else 0,0)[1])
    ec=len(layers)*(c.get('num_experts') or 0)
    e=p.ExpertSpec(0,0,c['hidden_size'],c.get('moe_intermediate_size') or 1,group_size,None,None,None)
    extent=p.expert_info(e)[-1] if ec else 0
    # Reserve 4 KiB for metadata: an estimate, since its eventual size includes measured statistics.
    pos=p.align(128+4096,64)+128*len(specs)+128*ec; pos=p.align(pos,256)
    for n in specs: pos=p.align(pos,256)+n
    for _ in range(ec): pos=p.align(pos,256)+extent
    full_v=[i for i,t in enumerate(c['layer_types']) if t=='full_attention' and f'layers.{i}.self_attn.v_proj.weight' in names]
    fused=c['attention_k_eq_v'] and not full_v if source=='index' else None
    rotary=c['rope_parameters']['full_attention']['partial_rotary_factor']*c['global_head_dim']
    return {'model_type':c['model_type'],'source':source,'tensor_count':len(specs),'expert_count':ec,'estimated_bytes':pos,'estimated_flags':((1 if fused else 0)|(2 if ec else 0)|(4 if specs or ec else 0)|(8 if fused and c['global_head_dim']==512 and rotary==128 else 0)) if fused is not None else None,'assumptions':'config-derived shapes; BF16 embeddings and q/k norms; F32 other norms; 4096-byte metadata; estimate only, actual shard shapes/dtypes and measured metadata are unverified'}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--hf-dir'); ap.add_argument('--out'); ap.add_argument('--group-size',type=int,choices=(64,128),default=128); ap.add_argument('--max-layers',type=int); ap.add_argument('--allow-unknown',action='store_true'); ap.add_argument('--validate-config'); a=ap.parse_args()
    if a.validate_config:
        print(json.dumps(validate_config(a.validate_config,a.group_size),indent=2)); return
    if not a.hf_dir or not a.out: ap.error('--hf-dir and --out required')
    print(json.dumps(import_hf(a.hf_dir,a.out,a.group_size,a.max_layers,a.allow_unknown),indent=2))
if __name__=='__main__': main()
