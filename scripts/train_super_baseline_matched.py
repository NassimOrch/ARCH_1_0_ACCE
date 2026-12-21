#!/usr/bin/env python3
"""120-step attention-only fine-tuned SuperAttention control for matched comparison."""
from __future__ import annotations
import sys,json,random,time,hashlib
from pathlib import Path
import torch,torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from arch import ARCHModel,DynamicCharTokenizer
from train_acce_variants import read_jsonl,encode_docs,draw_batch,eval_ce,sha

def main():
 torch.set_num_threads(2);seed=20261254;torch.manual_seed(seed);random.seed(seed)
 base=torch.load(ROOT/'artifacts/arch_model.pt',map_location='cpu',weights_only=False);tok=DynamicCharTokenizer.load(ROOT/'artifacts/tokenizer.json');cfg=base['config']
 def build():return ARCHModel(tok.vocab_size,d_model=cfg['d_model'],context_window=cfg['context_window'],pad_id=tok.pad_id,space_id=tok.space_id,meta_table=base['meta_table'],dtok_slots=16,ar_window=8,attention_mode='super')
 teacher=build();teacher.load_state_dict(base['model'],strict=True);teacher.eval()
 student=build();student.load_state_dict(base['model'],strict=True)
 for p in student.parameters():p.requires_grad_(False)
 for p in student.super_attention.parameters():p.requires_grad_(True)
 params=list(student.super_attention.parameters());opt=torch.optim.AdamW(params,lr=3e-4,weight_decay=0.01)
 train=encode_docs(read_jsonl(ROOT/'data/train.jsonl'),tok);val=encode_docs(read_jsonl(ROOT/'data/validation.jsonl'),tok);rng=random.Random(seed+101)
 best=float('inf');best_step=0;hist=[];t0=time.perf_counter();out=ROOT/'artifacts/super_finetuned';out.mkdir(exist_ok=True)
 for step in range(1,121):
  student.train();x,y=draw_batch(train,12,64,rng)
  with torch.no_grad():_,ta=teacher(x,phase=2)
  logits,aux=student(x,phase=2);ce=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1));dist=F.smooth_l1_loss(aux['super_context'],ta['super_context']);loss=ce+0.10*dist
  opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,1.0);opt.step()
  if step%30==0 or step==120:
   v=eval_ce(student,val,64,12,12,seed+step+8000);hist.append({'step':step,'train_ce':ce.item(),'teacher_distill':dist.item(),'validation_ce':v});print(json.dumps(hist[-1]),flush=True)
   if v<best:
    best=v;best_step=step;torch.save({'model':student.state_dict(),'mode':'super_finetuned','base_checkpoint_sha256':sha(ROOT/'artifacts/arch_model.pt'),'best_validation_ce':best,'best_step':best_step,'config':cfg,'training':{'steps':120,'batch_size':12,'seq_len':64,'seed':seed,'lr':3e-4,'distill_weight':0.10}},out/'best.pt')
 student.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=False)['model'],strict=True)
 report={'mode':'super_finetuned','steps':120,'best_validation_ce':best,'best_step':best_step,'elapsed_seconds':time.perf_counter()-t0,'trainable_parameter_count':sum(p.numel() for p in params),'history':hist}
 (out/'training_report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
