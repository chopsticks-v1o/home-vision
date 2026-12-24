# One-off: turn IDKiro/sdxs-512-dreamshaper (+ the sketch ControlNet) into the ONNX files realism.py uses.
# Needs: pip install torch diffusers transformers onnx   (CPU torch is fine). Download both repos first,
# edit B/O below, then copy the tokenizer/ folder next to the output. Output folder name: sdxs-512-dreamshaper.
import torch, os, sys
from diffusers import UNet2DConditionModel, ControlNetModel, AutoencoderTiny
from transformers import CLIPTextModel
B="/workspace/hv-models/sdxs-src/"; O="/workspace/hv-models/sdxs-onnx/"
f32=torch.float32
te=CLIPTextModel.from_pretrained(B+"base/text_encoder",torch_dtype=f32).eval()
unet=UNet2DConditionModel.from_pretrained(B+"base/unet",torch_dtype=f32).eval()
vae=AutoencoderTiny.from_pretrained(B+"base/vae",torch_dtype=f32).eval()
cn=ControlNetModel.from_pretrained(B+"sketch",torch_dtype=f32).eval()
for d in ("text_encoder","unet","vae_encoder","vae_decoder"): os.makedirs(O+d,exist_ok=True)
def exp(m,args,path,inn,outn,dyn):
    torch.onnx.export(m,args,path,input_names=inn,output_names=outn,dynamic_axes=dyn,opset_version=17,do_constant_folding=True,dynamo=False)
    print("exported",path,flush=True)
class TE(torch.nn.Module):
    def __init__(s): super().__init__(); s.m=te
    def forward(s,ids): return s.m(ids).last_hidden_state
exp(TE(),(torch.zeros(1,77,dtype=torch.int32),),O+"text_encoder/model.onnx",["input_ids"],["last_hidden_state"],{})
class Enc(torch.nn.Module):
    def __init__(s): super().__init__(); s.m=vae
    def forward(s,x): return s.m.encode(x).latents
class Dec(torch.nn.Module):
    def __init__(s): super().__init__(); s.m=vae
    def forward(s,z): return s.m.decode(z).sample
exp(Enc(),(torch.zeros(1,3,320,512),),O+"vae_encoder/model.onnx",["sample"],["latent"],{"sample":{2:"enc_h",3:"enc_w"}})
exp(Dec(),(torch.zeros(1,4,40,64),),O+"vae_decoder/model.onnx",["latent"],["sample"],{"latent":{2:"dec_h",3:"dec_w"}})
class CU(torch.nn.Module):
    def __init__(s): super().__init__(); s.u=unet; s.c=cn
    def forward(s,sample,timestep,ehs,cond,scale):
        d,m=s.c(sample,timestep,ehs,cond,conditioning_scale=1.0,return_dict=False)
        d=[x*scale for x in d]; m=m*scale
        return s.u(sample,timestep,ehs,down_block_additional_residuals=d,mid_block_additional_residual=m).sample
args=(torch.zeros(1,4,40,64),torch.tensor([999.]),torch.zeros(1,77,768),torch.zeros(1,3,320,512),torch.tensor([0.8]))
exp(CU(),args,O+"unet/model.onnx",["sample","timestep","encoder_hidden_states","cond","scale"],["out_sample"],
    {"sample":{2:"unet_h",3:"unet_w"},"cond":{2:"cond_h",3:"cond_w"}})
