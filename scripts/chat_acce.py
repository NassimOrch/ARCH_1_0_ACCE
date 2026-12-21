#!/usr/bin/env python3
"""Interactive CLI for ARCH 1.0 baseline and ACCE checkpoints."""
from __future__ import annotations
import argparse,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from arch import ARCHModel,DynamicCharTokenizer

def load_variant(name):
 base=torch.load(ROOT/'artifacts/arch_model.pt',map_location='cpu',weights_only=False)
 tok=DynamicCharTokenizer.load(ROOT/'artifacts/tokenizer.json');cfg=base['config']
 if name=='super_attention':
  mode='super';state=base['model']
 elif name=='super_finetuned':
  mode='super';state=torch.load(ROOT/'artifacts/super_finetuned/best.pt',map_location='cpu',weights_only=False)['model']
 else:
  mode=name;state=torch.load(ROOT/'artifacts'/name/'best.pt',map_location='cpu',weights_only=False)['model']
 model=ARCHModel(tok.vocab_size,d_model=cfg['d_model'],context_window=cfg['context_window'],pad_id=tok.pad_id,space_id=tok.space_id,
  meta_table=base['meta_table'],dtok_slots=16,ar_window=8,attention_mode=mode,
  acce_base='st' if mode=='acce_c_st' else 'emb',acce_rank=8)
 model.load_state_dict(state,strict=True);model.eval()
 return model,tok

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',choices=['super_attention','super_finetuned','acce_c_emb','acce_c_st','acce_d'],default='acce_d')
 ap.add_argument('--prompt',type=str,default=None);ap.add_argument('--max-new-chars',type=int,default=96);ap.add_argument('--sample',action='store_true');ap.add_argument('--temperature',type=float,default=.85);ap.add_argument('--top-k',type=int,default=24);ap.add_argument('--seed',type=int,default=987654321)
 a=ap.parse_args();torch.set_num_threads(2);model,tok=load_variant(a.model)
 def answer(prompt):
  ids=torch.tensor([tok.encode(prompt,add_bos=True,add_eos=False)])
  torch.manual_seed(a.seed)
  with torch.inference_mode():out=model.generate(ids,max_new_tokens=a.max_new_chars,temperature=a.temperature,top_k=a.top_k,eos_id=tok.eos_id,sample=a.sample)
  print(tok.decode(out[0,ids.shape[1]:].tolist()))
 if a.prompt is not None:answer(a.prompt);return
 print(f"ARCH 1.0 + ACCE research chat | model={a.model} | Ctrl-C to exit")
 while True:
  try:prompt=input('\nYou> ')
  except (EOFError,KeyboardInterrupt):print();break
  if not prompt.strip():continue
  print('Model> ',end='',flush=True);answer(prompt)
if __name__=='__main__':main()
