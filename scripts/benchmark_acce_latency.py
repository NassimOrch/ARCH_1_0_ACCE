#!/usr/bin/env python3
"""Repeat full ARCH forward latency measurement for all final checkpoints."""
from __future__ import annotations
import json, statistics, time, sys, hashlib, argparse
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from arch import ARCHModel,DynamicCharTokenizer

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--rounds',type=int,default=3);ap.add_argument('--warmups',type=int,default=8);ap.add_argument('--repeats',type=int,default=40);ap.add_argument('--threads',type=int,default=2)
 a=ap.parse_args();torch.set_num_threads(a.threads);torch.manual_seed(991)
 ck=torch.load(ROOT/'artifacts/arch_model.pt',map_location='cpu',weights_only=False);tok=DynamicCharTokenizer.load(ROOT/'artifacts/tokenizer.json');cfg=ck['config']
 modes={'super_attention':'super','super_finetuned':'super','acce_c_emb':'acce_c_emb','acce_c_st':'acce_c_st','acce_d':'acce_d'}
 models={}
 for name,mode in modes.items():
  m=ARCHModel(tok.vocab_size,d_model=cfg['d_model'],context_window=cfg['context_window'],pad_id=tok.pad_id,space_id=tok.space_id,meta_table=ck['meta_table'],dtok_slots=16,ar_window=8,attention_mode=mode,acce_base='st' if mode=='acce_c_st' else 'emb',acce_rank=8)
  if name=='super_attention':state=ck['model'];p=ROOT/'artifacts/arch_model.pt'
  else:
   p=ROOT/'artifacts'/('super_finetuned' if name=='super_finetuned' else name)/'best.pt'
   z=torch.load(p,map_location='cpu',weights_only=False);state=z['model']
  m.load_state_dict(state,strict=True);m.eval();models[name]=(m,sha(p))
 x=torch.randint(0,tok.vocab_size,(1,64));results={}
 with torch.inference_mode():
  for name,(m,h) in models.items():
   rounds=[]
   for r in range(a.rounds):
    for _ in range(a.warmups):m(x,phase=2)
    vals=[]
    for _ in range(a.repeats):
     t=time.perf_counter();m(x,phase=2);vals.append((time.perf_counter()-t)*1000)
    rounds.append({'median_ms':statistics.median(vals),'mean_ms':statistics.mean(vals),'p90_ms':sorted(vals)[int(.9*(len(vals)-1))]})
   medians=[x['median_ms'] for x in rounds]
   results[name]={'checkpoint_sha256':h,'rounds':rounds,'median_of_round_medians_ms':statistics.median(medians),'min_round_median_ms':min(medians),'max_round_median_ms':max(medians),'rounds_count':a.rounds,'warmups_per_round':a.warmups,'repeats_per_round':a.repeats}
   print(name,round(results[name]['median_of_round_medians_ms'],3), 'ms range',round(min(medians),3),round(max(medians),3),flush=True)
 out={'device':'CPU','threads':a.threads,'batch':1,'sequence':64,'scope':'full ARCHModel forward, not only attention kernel','results':results}
 (ROOT/'reports/acce_latency_repeats.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
