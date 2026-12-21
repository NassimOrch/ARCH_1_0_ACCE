from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description="Split a release ZIP into hash-verified parts.")
    ap.add_argument("archive",type=Path)
    ap.add_argument("--part-mb",type=int,default=190,help="Decimal MB per part; keep below 200 MB.")
    args=ap.parse_args()
    src=args.archive.resolve()
    if not src.is_file(): raise SystemExit(f"Missing archive: {src}")
    chunk_size=args.part_mb*1_000_000
    if chunk_size<=0 or chunk_size>=200_000_000: raise SystemExit("--part-mb must be between 1 and 199")
    parts=[]
    with src.open("rb") as f:
        i=1
        while True:
            data=f.read(chunk_size)
            if not data: break
            part=src.with_name(src.name+f".part{i:03d}")
            part.write_bytes(data)
            parts.append({"name":part.name,"bytes":len(data),"sha256":digest(part)})
            print(f"Wrote {part.name}: {len(data)} bytes")
            i+=1
    manifest={"format":"ARCH-SPLIT-1","archive_name":src.name,"archive_bytes":src.stat().st_size,
              "archive_sha256":digest(src),"part_bytes":chunk_size,"parts":parts}
    out=src.with_name(src.name+".parts.json")
    out.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(f"Manifest: {out}")
if __name__=="__main__": main()
