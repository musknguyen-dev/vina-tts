# Development tool, see README.md in this folder.
# Reference codes with the acoustic decoder in real float32 (upstream ships it quantised even in "fp32").
import json,numpy as np,logging,struct
logging.disable(logging.INFO)
b=open('models/vieneu/model.safetensors','rb').read(); n=struct.unpack('<Q',b[:8])[0]; H=json.loads(b[8:8+n])
def T(k):
    t=H['acoustic_decoder.'+k];a,c=t['data_offsets'];r=np.frombuffer(b[8+n+a:8+n+c],'<u2').astype(np.uint32)<<16
    return r.view(np.float32).reshape(t['shape'])
L='layers.0.'
W={k:T(k) for k in ['slot_pos_emb.weight','norm.weight']+[L+x for x in ['norm1.weight','norm2.weight','attn.qkv.weight','attn.o_proj.weight','attn.q_norm.weight','attn.k_norm.weight','ff_up.weight','ff_gate.weight','ff_down.weight']]}
rms=lambda x,w:x/np.sqrt((x*x).mean(-1,keepdims=True)+1e-6)*w
class Ac:
    def run(self,_,f):
        x=f['token_emb'][0]; p=f['position_ids'][0]; P=[v for k,v in f.items() if k not in('token_emb','position_ids')]
        x=x+W['slot_pos_emb.weight'][p]; S=len(x)
        q,k,v=[t.transpose(1,0,2) for t in (rms(x,W[L+'norm1.weight'])@W[L+'attn.qkv.weight'].T).reshape(S,3,8,96).transpose(1,0,2,3)]
        q=rms(q,W[L+'attn.q_norm.weight']);k=rms(k,W[L+'attn.k_norm.weight'])
        k=np.concatenate([P[0][0],k],1);v=np.concatenate([P[1][0],v],1)
        s=q@k.transpose(0,2,1)/np.sqrt(96); m=k.shape[1]
        s=np.where(np.arange(m)[None]<=(np.arange(S)+m-S)[:,None],s,-1e30); s=np.exp(s-s.max(-1,keepdims=True)); s/=s.sum(-1,keepdims=True)
        x=x+(s@v).transpose(1,0,2).reshape(S,768)@W[L+'attn.o_proj.weight'].T
        y=rms(x,W[L+'norm2.weight']); g=y@W[L+'ff_gate.weight'].T
        x=x+(g/(1+np.exp(-g))*(y@W[L+'ff_up.weight'].T))@W[L+'ff_down.weight'].T
        return [rms(x,W['norm.weight'])[None],k[None],v[None]]
from vieneu import Vieneu
v=Vieneu(backend='onnx',precision='fp32',threads=6); e=v.engine; e.sess_ac=Ac()
p=v._preset_voices['Hải Đăng']; spk=np.asarray(p['speaker_emb'],np.float32); codes=np.asarray(p['codes'])
G=json.load(open('gold/gold.json',encoding='utf-8')); dec=e._decode_codes
for g in G:
    cap=[]; e._decode_codes=lambda c:(cap.append(np.array(c)),dec(c))[1]
    e.infer(phonemes=g['phonemes'],ref_codes=codes,speaker_emb=spk,temperature=0.0); e._decode_codes=dec
    g['codes']=cap[0].tolist(); print(len(cap[0]))
json.dump(G,open('gold/f32/gold.json','w',encoding='utf-8'),ensure_ascii=False)
