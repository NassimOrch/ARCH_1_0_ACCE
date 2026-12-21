#!/usr/bin/env python3
"""Verify ARCH 1.0 + ACCE release integrity, checkpoints, prompts and tests."""
from __future__ import annotations
import argparse,hashlib,json,subprocess,sys,zipfile,os
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from arch import ARCHModel,DynamicCharTokenizer

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def check_manifest():
 lines=[x for x in (ROOT/'MANIFEST.sha256').read_text(encoding='utf-8').splitlines() if x.strip()]
 failures=[]
 for line in lines:
  expected,rel=line.split('  ',1);p=ROOT/rel
  if not p.is_file():failures.append('MISSING '+rel);continue
  got=sha(p)
  if got!=expected:failures.append(f'HASH {rel} expected {expected} got {got}')
 release=json.loads((ROOT/'release_manifest.json').read_text(encoding='utf-8'))
 listed=set(release['files']);checked={x.split('  ',1)[1] for x in lines}
 if listed-checked:failures.append('release_manifest files absent from manifest: '+', '.join(sorted(listed-checked)[:20]))
 for rec in release.get('file_records',[]):
  p=ROOT/rec['path']
  if not p.is_file():failures.append('release record missing: '+rec['path']);continue
  if p.stat().st_size!=rec['bytes']:failures.append('release record size mismatch: '+rec['path'])
  if sha(p)!=rec['sha256']:failures.append('release record SHA mismatch: '+rec['path'])
 if failures:raise RuntimeError('\n'.join(failures))
 return len(lines)

def check_archives():
 checked=0
 for p in ROOT.rglob('*.zip'):
  with zipfile.ZipFile(p) as z:
   bad=z.testzip()
   if bad:raise RuntimeError(f'ZIP CRC failure: {p.relative_to(ROOT)} member={bad}')
  checked+=1
 return checked

def check_data():
 split=json.loads((ROOT/'data/splits.json').read_text(encoding='utf-8'))
 assert split['fit_documents']==125 and split['internal_holdout_documents']==22
 assert split['source_train_documents']==147 and split['source_validation_documents']==33
 assert not (set(split['fit_source_hashes']) & set(split['holdout_source_hashes']))
 assert not (set(split['fit_source_hashes']) & set(split['validation_source_hashes']))
 assert not (set(split['holdout_source_hashes']) & set(split['validation_source_hashes']))

def check_checkpoints():
 base=torch.load(ROOT/'artifacts/arch_model.pt',map_location='cpu',weights_only=False)
 tok=DynamicCharTokenizer.load(ROOT/'artifacts/tokenizer.json');cfg=base['config']
 assert sha(ROOT/'artifacts/arch_model.pt')=='76cbf7d716cc20b3484820240643c328a7aab9a236d63160db1ca43ce46e740d', 'historical base checkpoint was altered'
 models={}
 def make(mode,base_name='emb'):
  return ARCHModel(tok.vocab_size,d_model=cfg['d_model'],context_window=cfg['context_window'],pad_id=tok.pad_id,
   space_id=tok.space_id,meta_table=base['meta_table'],dtok_slots=16,ar_window=8,attention_mode=mode,
   acce_base=base_name,acce_rank=8)
 models['super_attention']=(make('super'),base['model'])
 models['super_finetuned']=(make('super'),torch.load(ROOT/'artifacts/super_finetuned/best.pt',map_location='cpu',weights_only=False)['model'])
 for name in ('acce_c_emb','acce_c_st','acce_d'):
  state=torch.load(ROOT/'artifacts'/name/'best.pt',map_location='cpu',weights_only=False)['model']
  models[name]=(make(name,'st' if name=='acce_c_st' else 'emb'),state)
 x=torch.randint(0,tok.vocab_size,(1,16))
 counts={}
 for name,(m,state) in models.items():
  m.load_state_dict(state,strict=True);m.eval()
  with torch.inference_mode():logits,_=m(x,phase=2)
  assert logits.shape==(1,16,tok.vocab_size) and torch.isfinite(logits).all(),name
  counts[name]=sum(p.numel() for p in m.parameters())
 assert counts=={'super_attention':151182,'super_finetuned':151182,'acce_c_emb':145110,'acce_c_st':145110,'acce_d':102030}
 return counts

def check_prompt_logs():
 rows=[json.loads(x) for x in (ROOT/'reports/acce_prompt_responses.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
 assert len(rows)==120,len(rows)
 models=['super_attention','super_finetuned','acce_c_emb','acce_c_st','acce_d']
 prompt_ids=[f'P{i:02d}' for i in range(1,13)]
 seen=set()
 for r in rows:
  key=(r['prompt_id'],r['model'],r['decoding_mode'])
  assert key not in seen,('duplicate generation record',key)
  seen.add(key)
  assert r['model'] in models and r['prompt_id'] in prompt_ids
  assert r['decoding_mode'] in ('greedy','sample')
  assert r['generated_character_count']==72
  assert len(r['generated_token_ids'])==72
  assert isinstance(r['response'],str) and isinstance(r['prompt'],str)
  p=ROOT/'artifacts/arch_model.pt' if r['model']=='super_attention' else ROOT/'artifacts'/('super_finetuned' if r['model']=='super_finetuned' else r['model'])/'best.pt'
  assert r['checkpoint_sha256']==sha(p),(r['prompt_id'],r['model'],r['decoding_mode'],'checkpoint hash mismatch')
 assert len(seen)==120
 individual=list((ROOT/'reports/prompt_responses').rglob('*.json'))
 assert len(individual)==120,len(individual)
 with (ROOT/'reports/acce_prompt_responses.csv').open(encoding='utf-8-sig',newline='') as f:
  import csv
  assert len(list(csv.DictReader(f)))==120
 with (ROOT/'reports/acce_prompt_suite.json').open(encoding='utf-8') as f:
  suite=json.load(f)
 assert len(suite)==12
 return len(rows)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--skip-tests',action='store_true');a=ap.parse_args()
 torch.set_num_threads(2)
 n=check_manifest();z=check_archives();check_data();counts=check_checkpoints();p=check_prompt_logs()
 if not a.skip_tests:
  r=subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,env={**os.environ,'PYTHONPATH':str(ROOT/'src'),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','PYTHONDONTWRITEBYTECODE':'1'})
  if r.returncode:raise SystemExit(r.returncode)
 print(json.dumps({'status':'PASS','manifest_entries':n,'zip_archives_crc_checked':z,'model_parameter_counts':counts,'prompt_response_records':p,'tests':'executed' if not a.skip_tests else 'skipped'},indent=2))
if __name__=='__main__':main()
