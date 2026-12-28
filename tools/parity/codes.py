# Development tool, see README.md in this folder.
import json,numpy as np,logging,sys
logging.disable(logging.INFO)
from vieneu import Vieneu
from vieneu_utils.phonemize_text import normalize_to_chunks_v3_with_gaps, phonemize_text_with_emotions
v=Vieneu(backend='onnx',precision='fp32',threads=4); e=v.engine
S=[l.strip() for l in open('sentences.txt',encoding='utf-8') if l.strip()]
p=v._preset_voices['Hải Đăng']; print({k:type(x) for k,x in p.items()})
spk=np.asarray(p['speaker_emb'],np.float32); codes=np.asarray(p['codes'])
out=[]
for i,s in enumerate(S[:3]):
    ch,_=normalize_to_chunks_v3_with_gaps(s); ph=phonemize_text_with_emotions(ch[0])
    rows=e._build_rows(ph,codes,16); emb=e._embed_rows(rows,e._speaker_anchor(spk))
    pre=e.sess_pre.run(None,{'inputs_embeds':emb}); h=pre[0]
    if i==0:
        emb[0].astype('<f4').tofile('gold/emb0.f32'); h[0].astype('<f4').tofile('gold/hid0.f32')
    cap=[]; dec=e._decode_codes
    e._decode_codes=lambda c:(cap.append(np.array(c)),dec(c))[1]
    w=e.infer(phonemes=ph,ref_codes=codes,speaker_emb=spk,temperature=0.0)
    e._decode_codes=dec
    out.append(dict(text=s,phonemes=ph,ids=rows[:,0].tolist(),codes=cap[0].tolist()))
    if i==0: w.astype('<f4').tofile('gold/wav0.f32')
    print(i,rows.shape,len(cap[0]),ph)
json.dump(out,open('gold/gold.json','w',encoding='utf-8'),ensure_ascii=False)
