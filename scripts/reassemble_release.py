from __future__ import annotations
import argparse, hashlib, json, zipfile
from pathlib import Path

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description="Reassemble and verify split ARCH ZIP parts.")
    ap.add_argument("parts_manifest",type=Path)
    ap.add_argument("--output",type=Path,default=None)
    args=ap.parse_args()
    mp=args.parts_manifest.resolve()
    if not mp.is_file(): raise SystemExit(f"Missing parts manifest: {mp}")
    m=json.loads(mp.read_text(encoding="utf-8"))
    out=(args.output.resolve() if args.output else mp.parent/m["archive_name"])
    tmp=out.with_suffix(out.suffix+".assembling")
    total=0
    with tmp.open("wb") as dest:
        for part in m["parts"]:
            p=mp.parent/part["name"]
            if not p.is_file(): raise SystemExit(f"Missing part: {p}")
            if p.stat().st_size!=part["bytes"] or digest(p)!=part["sha256"]:
                raise SystemExit(f"Part integrity failure: {p.name}")
            with p.open("rb") as src:
                for b in iter(lambda:src.read(1024*1024),b""):
                    dest.write(b); total+=len(b)
    tmp.replace(out)
    if total!=m["archive_bytes"] or digest(out)!=m["archive_sha256"]:
        out.unlink(missing_ok=True)
        raise SystemExit("Reassembled archive size/SHA-256 mismatch.")
    with zipfile.ZipFile(out) as z:
        bad=z.testzip()
    if bad:
        out.unlink(missing_ok=True)
        raise SystemExit(f"ZIP CRC failure at {bad}")
    print(f"OK: {out} ({total} bytes); all parts, full SHA-256 and ZIP CRC verified.")
if __name__=="__main__": main()
