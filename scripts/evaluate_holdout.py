from __future__ import annotations
import json,sys,time,random,hashlib,resource
from pathlib import Path
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from arch import DynamicCharTokenizer, ARCHModel

def rows(path): return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
def meta_table(tok):
    table=torch.zeros(tok.vocab_size,6)
    for i,ch in enumerate(tok.itos):
        if i<4: continue
        table[i]=torch.tensor([ord(ch)/0x10FFFF,float(ch.isalpha()),float(ch.isdigit()),
          float(ch.isspace()),float(ch.isupper()),float(not(ch.isalnum() or ch.isspace()))])
    return table

def main():
    torch.set_num_threads(2)
    ck=torch.load(ROOT/"artifacts/arch_model.pt",map_location="cpu",weights_only=False)
    tok=DynamicCharTokenizer.load(ROOT/"artifacts/tokenizer.json")
    model=ARCHModel(tok.vocab_size,d_model=ck["config"]["d_model"],
       context_window=ck["config"]["context_window"],pad_id=tok.pad_id,
       space_id=tok.space_id,meta_table=ck["meta_table"],dtok_slots=16,ar_window=8)
    model.load_state_dict(ck["model"]); model.eval()
    docs=rows(ROOT/"data/holdout_internal.jsonl")
    rng=random.Random(880021)
    # Locked internal holdout next-character loss: sampled once after model freeze.
    losses=[]
    with torch.no_grad():
        for _ in range(64):
            batch=[]
            for _b in range(16):
                doc=docs[rng.randrange(len(docs))]["text"]
                ids=tok.encode(doc,add_bos=True,add_eos=True)
                start=rng.randrange(0,len(ids)-65)
                batch.append(ids[start:start+65])
            x=torch.tensor([v[:-1] for v in batch],dtype=torch.long)
            y=torch.tensor([v[1:] for v in batch],dtype=torch.long)
            logits,_=model(x,phase=2)
            losses.append(float(F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1)).item()))
    holdout_ce=sum(losses)/len(losses)
    # Three prompt locations per held-out document, 66 preserved generations.
    records=[]
    for di,doc in enumerate(docs):
        text=doc["text"]
        for pi,frac in enumerate((0.20,0.50,0.80)):
            cut=int(len(text)*frac)
            cut=max(128,min(cut,len(text)-128))
            prompt=text[:cut]
            ctx=tok.encode(prompt[-ck["config"]["context_window"]:],add_bos=False)
            ctx=ctx[-ck["config"]["context_window"]:]
            # Left-pad shorter prompt tails using BOS so every prompt has equal length.
            ctx=[tok.bos_id]*(ck["config"]["context_window"]-len(ctx))+ctx
            records.append({"doc_index":di,"prompt_index":pi,"source_path":doc["source_path"],
                "source_sha256":doc["sha256"],"prompt_text":prompt,
                "reference_continuation":text[cut:cut+128],"input_ids":ctx,
                "cut_fraction":frac})
    batch=torch.tensor([r["input_ids"] for r in records],dtype=torch.long)
    torch.manual_seed(987654321)
    t0=time.perf_counter()
    with torch.no_grad():
        generated=model.generate(batch,max_new_tokens=128,temperature=0.85,top_k=24,
                                 eos_id=tok.eos_id,sample=True)
    elapsed=time.perf_counter()-t0
    gen_ids=generated[:,batch.shape[1]:].tolist()
    out_path=ROOT/"reports/generation_review.jsonl"
    with out_path.open("w",encoding="utf-8") as f:
        for r,g in zip(records,gen_ids):
            r2={k:v for k,v in r.items() if k!="input_ids"}
            r2["generated_response"]=tok.decode(g)
            r2["generation_config"]={"max_new_tokens":128,"temperature":0.85,"top_k":24,
                                      "sampling":"multinomial","seed":987654321}
            f.write(json.dumps(r2,ensure_ascii=False)+"\n")
    # Convenient human-readable transcript with all pairs, not selected excerpts.
    with (ROOT/"reports/generation_review.txt").open("w",encoding="utf-8") as f:
        for i,r in enumerate(records):
            f.write(f"\n{'='*88}\nTEST {i+1:03d} | {r['source_path']} | prompt cut={r['cut_fraction']:.0%}\n")
            f.write("\n[PROMPT]\n"+r["prompt_text"]+"\n")
            f.write("\n[REFERENCE CONTINUATION]\n"+r["reference_continuation"]+"\n")
            f.write("\n[ARCH GENERATED RESPONSE]\n"+tok.decode(gen_ids[i])+"\n")
    metrics={"evaluation":"locked internal document holdout sampled once after training",
      "holdout_documents":len(docs),"generation_cases":len(records),
      "holdout_next_character_cross_entropy_64x16_batches":holdout_ce,
      "holdout_perplexity":float(torch.exp(torch.tensor(holdout_ce)).item()),
      "generation_total_new_tokens":int(sum(len(x) for x in gen_ids)),
      "generation_elapsed_seconds":elapsed,
      "generation_tokens_per_second":sum(len(x) for x in gen_ids)/max(elapsed,1e-9),
      "generation_mean_new_chars_per_prompt":sum(len(x) for x in gen_ids)/len(gen_ids),
      "checkpoint_best_validation_ce":ck["best_val_ce"],"checkpoint_best_phase":ck["best_phase"],
      "checkpoint_global_step":ck["global_step"],"parameters":sum(p.numel() for p in model.parameters()),
      "device":"CPU","ood_test":"not run: 76-document OOD file absent from supplied archive"}
    (ROOT/"reports/holdout_metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(metrics,ensure_ascii=False,indent=2))
    print("saved",out_path, "and generation_review.txt")
if __name__=="__main__": main()
