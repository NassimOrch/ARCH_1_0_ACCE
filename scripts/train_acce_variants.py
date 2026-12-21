#!/usr/bin/env python3
"""Fine-tune ACCE attention variants from the supplied ARCH-1.0 checkpoint.

Only the ACCE attention modules are trainable. All existing ARCH-1.0 modules are
copied from the original checkpoint and frozen. The original SuperAttention
model acts as a frozen teacher and reference baseline.
"""
from __future__ import annotations
import argparse, hashlib, json, random, time, sys, copy
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from arch import ARCHModel, DynamicCharTokenizer
from arch.acce import teacher_residual_targets, acce_gate_calibration_loss


def sha(p:Path):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()

def read_jsonl(p):
 return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]

def meta_table(tok):
 table=torch.zeros(tok.vocab_size,6)
 for i,ch in enumerate(tok.itos):
  if i<4: continue
  table[i]=torch.tensor([ord(ch)/0x10FFFF,float(ch.isalpha()),float(ch.isdigit()),float(ch.isspace()),float(ch.isupper()),float(not(ch.isalnum() or ch.isspace()))])
 return table

def encode_docs(rows,tok):
 return [tok.encode(r['text'],add_bos=True,add_eos=True) for r in rows if len(r.get('text',''))>4]

def draw_batch(docs,batch,seq,rng):
 eligible=[d for d in docs if len(d)>=seq+1]
 chosen=[]
 for _ in range(batch):
  d=eligible[rng.randrange(len(eligible))]
  st=rng.randrange(0,len(d)-seq)
  chosen.append(d[st:st+seq+1])
 return torch.tensor([x[:-1] for x in chosen],dtype=torch.long),torch.tensor([x[1:] for x in chosen],dtype=torch.long)

@torch.no_grad()
def eval_ce(model,docs,seq,batch,steps,seed):
 model.eval(); rng=random.Random(seed); out=[]
 for _ in range(steps):
  x,y=draw_batch(docs,batch,seq,rng)
  logits,_=model(x,phase=2)
  out.append(float(F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1)).item()))
 return sum(out)/len(out)

def build_model(ck,tok,mode):
 cfg=ck['config']
 model=ARCHModel(tok.vocab_size,d_model=cfg['d_model'],context_window=cfg['context_window'],pad_id=tok.pad_id,
  space_id=tok.space_id,meta_table=ck['meta_table'],dtok_slots=16,ar_window=8,attention_mode=mode,
  acce_base='st' if mode=='acce_c_st' else 'emb',acce_rank=8)
 # Load every compatible non-attention parameter; SuperAttention is replaced by ACCE.
 dst=model.state_dict(); src=ck['model']; copied=[]; skipped=[]
 for k in list(dst):
  if k in src and dst[k].shape==src[k].shape:
   dst[k]=src[k].clone();copied.append(k)
  else: skipped.append(k)
 model.load_state_dict(dst,strict=True)
 return model,copied,skipped

def transfer_teacher_attention(teacher,student,mode):
 old=teacher.super_attention
 if mode in ('acce_c_emb','acce_c_st'):
  base=2 if mode=='acce_c_emb' else 1
  new=student.acce_attention
  with torch.no_grad():
   new.base_attention.in_proj_weight.copy_(torch.cat([old.q_proj[base].weight,old.k_proj[base].weight,old.v_proj[base].weight],dim=0))
   if new.base_attention.in_proj_bias is not None: new.base_attention.in_proj_bias.zero_()
   new.base_attention.out_proj.weight.copy_(old.out_proj[base].weight)
   if new.base_attention.out_proj.bias is not None: new.base_attention.out_proj.bias.zero_()
   new.output_norm.weight.copy_(old.norm.weight);new.output_norm.bias.copy_(old.norm.bias)
   for corr in new.correctors:
    corr.base_align.weight.copy_(torch.eye(student.d_model))
   # Low-amplitude correction initialization; distillation will learn useful residuals.
   for corr in new.correctors:
    torch.nn.init.normal_(corr.to_hidden.weight,mean=0.0,std=1e-3)
    torch.nn.init.constant_(corr.gate[-1].bias,-2.0)
 elif mode=='acce_d':
  new=student.acce_distributed; hd=new.head_dim
  with torch.no_grad():
   for i in range(4):
    br=new.branches[i]
    br.q.weight.copy_(old.q_proj[i].weight[:hd])
    br.k.weight.copy_(old.k_proj[i].weight[:hd])
    br.v.weight.copy_(old.v_proj[i].weight[:hd])
   cols=[]
   for i in range(4): cols.append(old.out_proj[i].weight[:,:hd])
   new.out.weight.copy_(torch.cat(cols,dim=1))
   new.norm.weight.copy_(old.norm.weight);new.norm.bias.copy_(old.norm.bias)
 else: raise ValueError(mode)

def train_variant(mode,teacher,base_ck,tok,train_docs,val_docs,args):
 torch.manual_seed(args.seed + {'acce_c_emb':11,'acce_c_st':22,'acce_d':33}[mode])
 student,copied,skipped=build_model(base_ck,tok,mode)
 transfer_teacher_attention(teacher,student,mode)
 # Only the new ACCE attention module is optimized; all inherited ARCH modules stay frozen.
 for p in student.parameters(): p.requires_grad_(False)
 train_module=student.acce_attention if mode.startswith('acce_c') else student.acce_distributed
 for p in train_module.parameters(): p.requires_grad_(True)
 params=[p for p in student.parameters() if p.requires_grad]
 opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=0.01)
 rng=random.Random(args.seed+101)
 best=float('inf'); best_step=0; history=[]; t0=time.perf_counter()
 outdir=ROOT/'artifacts'/mode; outdir.mkdir(parents=True,exist_ok=True)
 for step in range(1,args.steps+1):
  student.train();teacher.eval()
  x,y=draw_batch(train_docs,args.batch_size,args.seq_len,rng)
  with torch.no_grad():
   teacher_levels=teacher.token_builder(x)
   teacher_aligned,_,_=teacher.dtokspace(teacher_levels,phase=2)
   teacher_weights,teacher_active=teacher.hltc_s(teacher_aligned,phase=2)
   teacher_ctx,teacher_per_level,teacher_pre=teacher.super_attention.forward_with_level_outputs(teacher_aligned,teacher_weights)
  logits,aux=student(x,phase=2)
  ce=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1))
  distill=F.smooth_l1_loss(aux['super_context'],teacher_ctx)
  residual_loss=torch.zeros((),dtype=ce.dtype)
  global_residual_loss=torch.zeros((),dtype=ce.dtype)
  gate_calibration_loss=torch.zeros((),dtype=ce.dtype)
  if mode in ('acce_c_emb','acce_c_st'):
   base_idx=2 if mode=='acce_c_emb' else 1
   teacher_targets_list,total_target,aux_indices=teacher_residual_targets(teacher_per_level,teacher_weights,base_idx,total_levels=5)
   teacher_targets=torch.stack(teacher_targets_list,dim=2)
   pred=aux['acce_level_corrections']
   residual_loss=F.smooth_l1_loss(pred,teacher_targets)
   global_residual_loss=F.smooth_l1_loss(aux['acce_corrections'],total_target)
   gate_calibration_loss=acce_gate_calibration_loss(aux['acce_gates'],teacher_targets_list,teacher_per_level[base_idx])
  # Explicit teacher-residual supervision for ACCE-C; aggregate distillation for ACCE-D.
  loss=ce + args.distill_weight*distill
  if mode in ('acce_c_emb','acce_c_st'):
   loss=loss + 0.10*residual_loss + 0.10*global_residual_loss + 0.10*gate_calibration_loss
  opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,1.0);opt.step()
  if step%args.eval_every==0 or step==args.steps:
   val=eval_ce(student,val_docs,args.seq_len,args.eval_batch,args.eval_batches,args.seed+step+7000)
   rec={'mode':mode,'step':step,'train_ce':float(ce.item()),'teacher_distill':float(distill.item()),'residual_loss':float(residual_loss.item()),'global_residual_loss':float(global_residual_loss.item()),'gate_calibration_loss':float(gate_calibration_loss.item()),'total_loss':float(loss.item()),'validation_ce':val}
   history.append(rec);print(json.dumps(rec),flush=True)
   if val<best:
    best=val;best_step=step
    torch.save({'model':student.state_dict(),'mode':mode,'config':{
      'd_model':base_ck['config']['d_model'],'context_window':base_ck['config']['context_window'],
      'vocab_size':tok.vocab_size,'dtok_slots':16,'ar_window':8,'attention_mode':mode,
      'acce_base':'st' if mode=='acce_c_st' else 'emb','acce_rank':8,
      'head_allocation':[1,1,1,1,0] if mode=='acce_d' else None},
      'base_checkpoint_sha256':sha(ROOT/'artifacts/arch_model.pt'),'best_validation_ce':best,
      'best_step':best_step,'training_config':vars(args),'copied_shared_keys':copied,
      'new_attention_parameter_count':sum(p.numel() for p in params)},outdir/'best.pt')
 # Restore best selected state.
 ckpt=torch.load(outdir/'best.pt',map_location='cpu',weights_only=False)
 student.load_state_dict(ckpt['model'],strict=True);student.eval()
 report={'mode':mode,'best_validation_ce':best,'best_step':best_step,'elapsed_seconds':time.perf_counter()-t0,
  'steps':args.steps,'trainable_parameter_count':sum(p.numel() for p in params),
  'total_parameter_count':sum(p.numel() for p in student.parameters()),'copied_shared_keys':len(copied),
  'unmatched_or_new_state_keys':skipped,'history':history}
 (outdir/'training_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
 return student,report

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=120);ap.add_argument('--batch-size',type=int,default=12);ap.add_argument('--seq-len',type=int,default=64)
 ap.add_argument('--eval-every',type=int,default=30);ap.add_argument('--eval-batches',type=int,default=12);ap.add_argument('--eval-batch',type=int,default=12)
 ap.add_argument('--lr',type=float,default=3e-4);ap.add_argument('--distill-weight',type=float,default=0.10);ap.add_argument('--seed',type=int,default=20261220);ap.add_argument('--threads',type=int,default=2);ap.add_argument('--variants',nargs='+',default=['acce_c_emb','acce_c_st','acce_d'])
 args=ap.parse_args();torch.set_num_threads(args.threads)
 data=ROOT/'data';arts=ROOT/'artifacts'
 base_ck=torch.load(arts/'arch_model.pt',map_location='cpu',weights_only=False)
 tok=DynamicCharTokenizer.load(arts/'tokenizer.json')
 teacher=ARCHModel(tok.vocab_size,d_model=base_ck['config']['d_model'],context_window=base_ck['config']['context_window'],pad_id=tok.pad_id,
  space_id=tok.space_id,meta_table=base_ck['meta_table'],dtok_slots=16,ar_window=8,attention_mode='super')
 teacher.load_state_dict(base_ck['model'],strict=True);teacher.eval()
 for p in teacher.parameters():p.requires_grad_(False)
 train_docs=encode_docs(read_jsonl(data/'train.jsonl'),tok);val_docs=encode_docs(read_jsonl(data/'validation.jsonl'),tok)
 base_val=eval_ce(teacher,val_docs,args.seq_len,args.eval_batch,48,args.seed+300)
 print(json.dumps({'baseline':'super_attention_frozen','validation_ce':base_val,'parameters':sum(p.numel() for p in teacher.parameters())}),flush=True)
 results={'baseline_super_validation_ce':base_val,'base_checkpoint_sha256':sha(arts/'arch_model.pt'),'args':vars(args),'variants':{}}
 for mode in args.variants:
  model,report=train_variant(mode,teacher,base_ck,tok,train_docs,val_docs,args)
  report['validation_ce_baseline_reference']=base_val
  results['variants'][mode]=report
 (ROOT/'reports'/'acce_training_summary.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
 print(json.dumps({'status':'all_variants_trained','summary':str(ROOT/'reports'/'acce_training_summary.json')}),flush=True)
if __name__=='__main__':main()
