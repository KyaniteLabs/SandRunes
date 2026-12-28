"""Small authenticated native-loadable KENG fixture, matching C++ loader contract."""
from pathlib import Path
import hashlib,json,struct

def write_keng(path: Path, *, corrupt_payload=False):
    payload=bytearray()
    def append(fmt, values, align):
        payload.extend(bytes((-len(payload))%align))
        off=len(payload);data=struct.pack(fmt,*values);payload.extend(data)
        return {"offset":off,"nbytes":len(data)}
    sections={
        "canonical_map":append("<4i",[0,1,2,3],4),
        "shared_multipliers":append("<2Q",[1315423911,2654435761],8),
        "shared_head_vocab_sizes":append("<I",[2],4),
        "shared_head_offsets":append("<I",[0],4),
        "shared_table":append("<8f",[.1,.2,.3,.4,.5,.6,.7,.8],4),
    }
    sections["layers"]=[{"layer_id":0,"down_proj":append("<8H",[0]*8,2),
        "up_kv":append("<16H",[0]*16,2),"egate":append("<4f",[1]*4,4),
        "alpha_engram":append("<f",[.25],4)}]
    hdr={"mode":"qwen4_ple","hidden_size":4,"vocab_size":4,"canonical_vocab_size":4,
        "core_start":0,"core_end":1,"max_passes":1,"ngram_size":2,"heads_per_ngram":1,
        "n_heads":1,"head_dim":4,"embed_dim":4,"ple_rank":2,"total_rows":2,
        "engram_pad_id":0,"mask_dead_tokens":True,"norm_eps":.00001,"table_dtype":"f32",
        "dense_dtype":"f16","payload_sha256":hashlib.sha256(payload).hexdigest(),"sections":sections}
    head=json.dumps(hdr,separators=(",",":")).encode();off=(64+len(head)+15)&~15
    fmt="<4sIIIQQQQ16s";args=(b"KENG",1,(1<<1)|(1<<4),16,64,len(head),off,len(payload))
    pre=struct.pack(fmt,*args,bytes(16));auth=hashlib.sha256(pre+head+payload).digest()[:16]
    if corrupt_payload:payload[-1]^=1
    path.write_bytes(struct.pack(fmt,*args,auth)+head+bytes(off-64-len(head))+payload)
