# Development tool, see README.md in this folder.
import numpy as np,logging,soundfile as sf
logging.disable(logging.INFO)
from vieneu import Vieneu
v=Vieneu(backend='onnx',precision='int8',threads=6); e=v.engine
x,sr=sf.read('gold/base_fp32_03.wav',dtype='float32'); x=x[:8*sr]; rng=np.random.default_rng(0)
x=(x+rng.normal(0,.003,len(x))).astype('<f4'); print(sr,len(x)/sr)
x.tofile('gold/clone_in.f32')
e._ensure_speaker_encoder().embed(x,sr).astype('<f4').tofile('gold/clone_spk.f32')
e.denoiser.denoise(x,sr).astype('<f4').tofile('gold/clone_den.f32')
c=np.asarray(e._encode_ref_wav(x,sr)); print(c.shape); c.astype('<f4').tofile('gold/clone_codes.f32')
