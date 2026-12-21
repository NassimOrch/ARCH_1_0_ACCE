#!/usr/bin/env python3
"""Matched validation/holdout, latency and prompt-response evaluation.

The original internal holdout was already opened in the ARCH-1.0 release; its
metrics here are therefore explicitly diagnostic/reused, not a fresh sealed test.
"""
from __future__ import annotations
import json,random,time,hashlib,sys,statistics,argparse
from pathlib import Path
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from arch import ARCHModel,DynamicCharTokenizer

PROMPTS=[
 ('P01','fr','Dans ARCH, le rôle de Kan est de'),
 ('P02','fr','Le dTokSpace permet de'),
 ('P03','fr','Super Attention combine'),
 ('P04','fr','Le mécanisme DperD'),
 ('P05','fr','HLCTC-S sélectionne'),
 ('P06','fr','Une attention causale'),
 ('P07','fr','ARCH 1.0 utilise'),
 ('P08','fr','La perplexité mesure'),
 ('P09','en','In ARCH, the role of HLCTC is'),
 ('P10','en','Dynamic token levels include'),
 ('P11','en','A causal attention mask prevents'),
 ('P12','en','The purpose of ACCE is'),
]

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def rows(p):return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
def encdocs(rs,tok):return [tok.encode(r['text'],True,True) for r in rs if len(r.get('text',''))>4]
def draw_batch(docs,batch,seq,rng):
 eligible=[d for d in docs if len(d)>=seq+1];xs=[];ys=[]
 for _ in range(batch):
  d=eligible[rng.randrange(len(eligible))];st=rng.randrange(0,len(d)-seq);v=d[st:st+seq+1];xs.append(v[:-1]);ys.append(v[1:])
 return torch.tensor(xs,dtype=torch.long),torch.tensor(ys,dtype=torch.long)

def build_models():
 ck=torch.load(ROOT/'artifacts/arch_model.pt',map_location='cpu',weights_only=False)
 tok=DynamicCharTokenizer.load(ROOT/'artifacts/tokenizer.json');cfg=ck['config']
 models={}
 teacher=ARCHModel(tok.vocab_size,d_model=cfg['d_model'],context_window=cfg['context_window'],pad_id=tok.pad_id,space_id=tok.space_id,meta_table=ck['meta_table'],dtok_slots=16,ar_window=8,attention_mode='super')
 teacher.load_state_dict(ck['model'],strict=True);teacher.eval();models['super_attention']=teacher
 # Same-budget control: original SuperAttention fine-tuned for 120 steps, attention-only.
 sft=torch.load(ROOT/'artifacts/super_finetuned/best.pt',map_location='cpu',weights_only=False)
 super_ft=ARCHModel(tok.vocab_size,d_model=cfg['d_model'],context_window=cfg['context_window'],pad_id=tok.pad_id,space_id=tok.space_id,meta_table=ck['meta_table'],dtok_slots=16,ar_window=8,attention_mode='super')
 super_ft.load_state_dict(sft['model'],strict=True);super_ft.eval();models['super_finetuned']=super_ft
 for mode in ('acce_c_emb','acce_c_st','acce_d'):
  sv=torch.load(ROOT/'artifacts'/mode/'best.pt',map_location='cpu',weights_only=False)
  m=ARCHModel(tok.vocab_size,d_model=cfg['d_model'],context_window=cfg['context_window'],pad_id=tok.pad_id,space_id=tok.space_id,meta_table=ck['meta_table'],dtok_slots=16,ar_window=8,attention_mode=mode,acce_base='st' if mode=='acce_c_st' else 'emb',acce_rank=8)
  m.load_state_dict(sv['model'],strict=True);m.eval();models[mode]=m
 return models,tok,ck

@torch.inference_mode()
def plan_eval(model,plan):
 losses=[]
 for x,y in plan:
  logits,_=model(x,phase=2)
  losses.append(float(F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1)).item()))
 ce=statistics.mean(losses)
 return {'cross_entropy':ce,'perplexity':float(torch.exp(torch.tensor(ce)).item()),'batches':len(losses),'target_characters':sum(y.numel() for _,y in plan)}

@torch.inference_mode()
def latency(model,seed=991):
 torch.manual_seed(seed);x=torch.randint(0,154,(1,64))
 for _ in range(6):model(x,phase=2)
 vals=[]
 for _ in range(40):
  t=time.perf_counter();model(x,phase=2);vals.append(time.perf_counter()-t)
 return {'median_forward_ms':statistics.median(vals)*1000,'mean_forward_ms':statistics.mean(vals)*1000,'p90_forward_ms':sorted(vals)[int(.9*(len(vals)-1))]*1000,'repeats':len(vals),'batch':1,'sequence':64}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--metrics-only',action='store_true');args=ap.parse_args()
 torch.set_num_threads(2)
 models,tok,base_ck=build_models()
 data=ROOT/'data';train_rows=rows(data/'train.jsonl');val_rows=rows(data/'validation.jsonl');hold_rows=rows(data/'holdout_internal.jsonl')
 val_docs=encdocs(val_rows,tok);hold_docs=encdocs(hold_rows,tok)
 # Identical fixed windows are used for every model.
 def make_plan(docs,seed,batches=64,batch=12,seq=64):
  r=random.Random(seed);return [draw_batch(docs,batch,seq,r) for _ in range(batches)]
 vplan=make_plan(val_docs,20261220,batches=64);hplan=make_plan(hold_docs,20261221,batches=64)
 result={'task':'ARCH-1.0 fallback with ACCE integration','date':'2026-12-20','device':'CPU','threads':2,
  'base_checkpoint_sha256':sha(ROOT/'artifacts/arch_model.pt'),
  'note_holdout':'The 22-document internal holdout had already been evaluated in the supplied ARCH-1.0 release. The results below are reused diagnostics, not an untouched sealed test and were not used for selection.',
  'model_metrics':{},'generation_config':{'max_new_tokens':96,'sample':{'temperature':0.85,'top_k':24,'seed':987654321},'greedy':{'sample':False},'threads':2},'prompt_generation_records':[]}
 for name,m in models.items():
  print('EVAL',name,flush=True)
  val=plan_eval(m,vplan);hold=plan_eval(m,hplan);lat=latency(m)
  result['model_metrics'][name]={'parameters':sum(p.numel() for p in m.parameters()),'validation':val,'holdout_internal_reused_diagnostic':hold,'latency':lat}
  print(name,'val',round(val['cross_entropy'],5),'holdout',round(hold['cross_entropy'],5),'forward_ms',round(lat['median_forward_ms'],3),flush=True)
 # Save metric evidence before generation so an interrupted generation pass cannot lose it.
 (ROOT/'reports'/'acce_evaluation_metrics.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
 if args.metrics_only:
  print('SAVED METRICS',ROOT/'reports'/'acce_evaluation_metrics.json',flush=True);return
 # Actual model outputs, identical prompt suite and settings.
 all_lines=[]
 for pid,lang,prompt in PROMPTS:
  ids=torch.tensor([tok.encode(prompt,add_bos=True,add_eos=False)],dtype=torch.long)
  for mode in ('greedy','sample'):
   for name,m in models.items():
    torch.manual_seed(987654321)
    t0=time.perf_counter()
    generated=m.generate(ids,max_new_tokens=96,temperature=0.85,top_k=24,eos_id=tok.eos_id,sample=(mode=='sample'))
    elapsed=time.perf_counter()-t0
    new_ids=generated[0,ids.shape[1]:].tolist()
    rec={'prompt_id':pid,'language':lang,'prompt':prompt,'model':name,'decoding_mode':mode,
      'response':tok.decode(new_ids),'generated_token_ids':new_ids,'generated_char_count':len(new_ids),
      'elapsed_seconds':elapsed,'characters_per_second':len(new_ids)/max(elapsed,1e-9),
      'seed':987654321,'max_new_tokens':96,'temperature':0.85 if mode=='sample' else None,
      'top_k':24 if mode=='sample' else None,
      'checkpoint_sha256':sha(ROOT/'artifacts/arch_model.pt') if name=='super_attention' else sha(ROOT/'artifacts'/name/'best.pt')}
    all_lines.append(rec);print('GEN',pid,mode,name,round(elapsed,2),'s',flush=True)
 result['prompt_generation_records']=len(all_lines)
 # Write full raw logs and human transcript.
 with (ROOT/'reports/acce_prompt_responses.jsonl').open('w',encoding='utf-8') as f:
  for r in all_lines:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 with (ROOT/'reports/acce_prompt_responses.txt').open('w',encoding='utf-8') as f:
  for r in all_lines:
   f.write('\n'+'='*88+'\n'+f"{r['prompt_id']} | {r['model']} | {r['decoding_mode']} | {r['elapsed_seconds']:.4f}s\n")
   f.write('[PROMPT]\n'+r['prompt']+'\n[RESPONSE]\n'+r['response']+'\n')
 (ROOT/'reports/acce_evaluation.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
 print('SAVED',ROOT/'reports/acce_evaluation.json','responses',len(all_lines),flush=True)
if __name__=='__main__':main()
