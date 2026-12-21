#!/usr/bin/env python3
"""Generate and atomically persist paired prompts for ARCH1 SuperAttention and ACCE variants."""
from __future__ import annotations
import argparse,json,hashlib,sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from arch import ARCHModel,DynamicCharTokenizer
PROMPTS=[('P01','fr','Dans ARCH, le rôle de Kan est de'),('P02','fr','Le dTokSpace permet de'),('P03','fr','Super Attention combine'),('P04','fr','Le mécanisme DperD'),('P05','fr','HLCTC-S sélectionne'),('P06','fr','Une attention causale'),('P07','fr','ARCH 1.0 utilise'),('P08','fr','La perplexité mesure'),('P09','en','In ARCH, the role of HLCTC is'),('P10','en','Dynamic token levels include'),('P11','en','A causal attention mask prevents'),('P12','en','The purpose of ACCE is')]
MODELS=('super_attention','super_finetuned','acce_c_emb','acce_c_st','acce_d')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def load_all():
 base=torch.load(ROOT/'artifacts/arch_model.pt',map_location='cpu',weights_only=False);tok=DynamicCharTokenizer.load(ROOT/'artifacts/tokenizer.json');cfg=base['config']
 models={}
 def make(mode):
  return ARCHModel(tok.vocab_size,d_model=cfg['d_model'],context_window=cfg['context_window'],pad_id=tok.pad_id,space_id=tok.space_id,meta_table=base['meta_table'],dtok_slots=16,ar_window=8,attention_mode=mode,acce_base='st' if mode=='acce_c_st' else 'emb',acce_rank=8)
 m=make('super');m.load_state_dict(base['model'],strict=True);models['super_attention']=m
 sft=torch.load(ROOT/'artifacts/super_finetuned/best.pt',map_location='cpu',weights_only=False)
 sftm=make('super');sftm.load_state_dict(sft['model'],strict=True);models['super_finetuned']=sftm
 for name in ('acce_c_emb','acce_c_st','acce_d'):
  ck=torch.load(ROOT/'artifacts'/name/'best.pt',map_location='cpu',weights_only=False)
  m=make(name);m.load_state_dict(ck['model'],strict=True);models[name]=m
 for m in models.values():m.eval()
 hashes={'super_attention':sha(ROOT/'artifacts/arch_model.pt'),'super_finetuned':sha(ROOT/'artifacts/super_finetuned/best.pt'),**{n:sha(ROOT/'artifacts'/n/'best.pt') for n in ('acce_c_emb','acce_c_st','acce_d')}}
 return models,tok,hashes

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int,default=12);ap.add_argument('--mode',choices=['greedy','sample'],required=True);ap.add_argument('--max-new-tokens',type=int,default=72);ap.add_argument('--threads',type=int,default=2)
 args=ap.parse_args();torch.set_num_threads(args.threads)
 if not 0<=args.start<=args.stop<=len(PROMPTS):raise ValueError('invalid range')
 models,tok,hashes=load_all();outroot=ROOT/'reports'/'prompt_responses'/args.mode;outroot.mkdir(parents=True,exist_ok=True)
 for pid,lang,prompt in PROMPTS[args.start:args.stop]:
  ids=torch.tensor([tok.encode(prompt,add_bos=True,add_eos=False)],dtype=torch.long)
  for name,m in models.items():
   out=outroot/f'{pid}_{name}.json'
   if out.exists():
    try:
     old=json.loads(out.read_text());
     if old.get('checkpoint_sha256')==hashes[name] and old.get('generation',{}).get('max_new_tokens')==args.max_new_tokens:continue
    except Exception:pass
   torch.manual_seed(987654321)
   t0=time.perf_counter()
   with torch.inference_mode():
    gen=m.generate(ids,max_new_tokens=args.max_new_tokens,temperature=0.85,top_k=24,eos_id=tok.eos_id,sample=(args.mode=='sample'))
   elapsed=time.perf_counter()-t0;new=gen[0,ids.shape[1]:].tolist();response=tok.decode(new)
   rec={'prompt_id':pid,'language':lang,'prompt':prompt,'model':name,'response':response,'generated_token_ids':new,'generated_character_count':len(new),'elapsed_seconds':elapsed,'characters_per_second':len(new)/max(elapsed,1e-9),'generation':{'mode':args.mode,'max_new_tokens':args.max_new_tokens,'temperature':0.85 if args.mode=='sample' else None,'top_k':24 if args.mode=='sample' else None,'seed':987654321,'threads':args.threads},'checkpoint_sha256':hashes[name]}
   tmp=out.with_suffix('.json.tmp');tmp.write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(out)
   print(f'{pid} {args.mode} {name} {elapsed:.3f}s {len(new)} chars',flush=True)
 print(f'COMPLETED range={args.start}:{args.stop} mode={args.mode}',flush=True)
if __name__=='__main__':main()
