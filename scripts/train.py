from __future__ import annotations
import argparse, json, random, time, hashlib, sys
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from arch import DynamicCharTokenizer, ARCHModel

def read_jsonl(path):
    rows=[]
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip(): rows.append(json.loads(line))
    return rows

def meta_table(tok):
    table=torch.zeros(tok.vocab_size,6)
    for i,ch in enumerate(tok.itos):
        if i < 4: continue
        table[i]=torch.tensor([ord(ch)/0x10FFFF, float(ch.isalpha()), float(ch.isdigit()),
                              float(ch.isspace()), float(ch.isupper()),
                              float(not (ch.isalnum() or ch.isspace()))])
    return table

def encode_docs(rows,tok):
    out=[]
    for row in rows:
        ids=tok.encode(row["text"],add_bos=True,add_eos=True)
        if len(ids)>4: out.append(ids)
    return out

def draw_batch(docs,batch,seq,rng,device):
    chosen=[]
    eligible=[d for d in docs if len(d)>=seq+1]
    for _ in range(batch):
        d=eligible[rng.randrange(len(eligible))]
        start=rng.randrange(0,len(d)-seq)
        chosen.append(d[start:start+seq+1])
    x=torch.tensor([a[:-1] for a in chosen],dtype=torch.long,device=device)
    y=torch.tensor([a[1:] for a in chosen],dtype=torch.long,device=device)
    return x,y

@torch.no_grad()
def eval_loss(model,docs,seq,batch_size,steps,seed,device,phase=2):
    model.eval()
    rng=random.Random(seed)
    vals=[]
    for _ in range(steps):
        x,y=draw_batch(docs,batch_size,seq,rng,device)
        logits,aux=model(x,phase=phase)
        ce=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1))
        vals.append(float(ce.item()))
    return sum(vals)/max(len(vals),1)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--steps",type=int,default=60,help="optimizer updates per curriculum phase")
    ap.add_argument("--batch-size",type=int,default=8)
    ap.add_argument("--seq-len",type=int,default=64)
    ap.add_argument("--d-model",type=int,default=64)
    ap.add_argument("--lr",type=float,default=3e-4)
    ap.add_argument("--seed",type=int,default=20261218)
    ap.add_argument("--threads",type=int,default=2)
    args=ap.parse_args()
    torch.manual_seed(args.seed); random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device=torch.device("cpu")
    data=ROOT/"data"; art=ROOT/"artifacts"; reports=ROOT/"reports"
    art.mkdir(exist_ok=True); reports.mkdir(exist_ok=True)
    train_rows=read_jsonl(data/"train.jsonl")
    val_rows=read_jsonl(data/"validation.jsonl")
    tok=DynamicCharTokenizer.from_texts([r["text"] for r in train_rows])
    tok.save(art/"tokenizer.json")
    train_docs=encode_docs(train_rows,tok); val_docs=encode_docs(val_rows,tok)
    if not train_docs or not val_docs: raise RuntimeError("empty train/validation corpus")
    cfg={"architecture":"ARCH-1.0/2.0 research hybrid",
         "d_model":args.d_model,"context_window":args.seq_len,"batch_size":args.batch_size,
         "steps_per_phase":args.steps,"learning_rate":args.lr,"seed":args.seed,
         "device":"cpu","vocab_size":tok.vocab_size,"training_documents":len(train_docs),
         "validation_documents":len(val_docs),"dtoken":"unicode character tokenizer + five causal levels",
         "dtokspace_slots":16,"attention":"four-level hierarchical causal QKV + local Attention-Revers force field"}
    (art/"config.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf-8")
    model=ARCHModel(tok.vocab_size,d_model=args.d_model,context_window=args.seq_len,
                    pad_id=tok.pad_id,space_id=tok.space_id,meta_table=meta_table(tok),
                    dtok_slots=16,ar_window=8).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=0.01)
    train_rng=random.Random(args.seed+1)
    history=[]
    best_val=float("inf"); best_phase=None; total_step=0
    t0=time.time()
    for phase in (1,2,3):
        model.train()
        for step in range(args.steps):
            x,y=draw_batch(train_docs,args.batch_size,args.seq_len,train_rng,device)
            logits,aux=model(x,phase=phase)
            ce=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1))
            loss=(ce + 0.02*aux["dtok"] + 0.015*aux["mps"] +
                  0.005*aux["stability"] + 0.02*aux["resonance"] +
                  0.002*aux["sparse"])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step(); total_step+=1
            if (step+1)%max(1,args.steps//5)==0 or step+1==args.steps:
                v=eval_loss(model,val_docs,args.seq_len,args.batch_size,8,
                            args.seed+phase*100+step,device,phase=phase)
                rec={"phase":phase,"step_in_phase":step+1,"global_step":total_step,
                     "train_loss":float(loss.item()),"train_ce":float(ce.item()),
                     "validation_ce":v,"lr":opt.param_groups[0]["lr"]}
                history.append(rec)
                print(json.dumps(rec),flush=True)
                if v < best_val:
                    best_val=v; best_phase=phase
                    torch.save({"model":model.state_dict(),"vocab_size":tok.vocab_size,
                                "config":cfg,"best_val_ce":best_val,"best_phase":best_phase,
                                "global_step":total_step,"meta_table":meta_table(tok)},
                               art/"arch_model.pt")
        # Save phase checkpoint history even when not best.
        torch.save({"model":model.state_dict(),"config":cfg,"phase":phase,"global_step":total_step},
                   art/f"phase_{phase}.pt")
    # Restore best validation checkpoint before reporting final validation.
    ck=torch.load(art/"arch_model.pt",map_location=device,weights_only=False)
    model.load_state_dict(ck["model"])
    final_val=eval_loss(model,val_docs,args.seq_len,args.batch_size,24,args.seed+999,device,phase=2)
    (reports/"train_history.json").write_text(json.dumps({"config":cfg,"best_val_ce":best_val,
      "best_phase":best_phase,"final_validation_ce_24_batches":final_val,
      "elapsed_seconds":time.time()-t0,"history":history},indent=2),encoding="utf-8")
    print(json.dumps({"status":"trained","best_val_ce":best_val,"final_val_ce":final_val,
                      "best_phase":best_phase,"steps":total_step,
                      "elapsed_seconds":time.time()-t0,"parameters":sum(p.numel() for p in model.parameters())}),flush=True)

if __name__=="__main__": main()
