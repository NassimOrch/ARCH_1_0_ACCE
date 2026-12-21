from __future__ import annotations
import hashlib, json, math, time
from pathlib import Path

class TSNCore:
    def inspect(self, text: str, max_chars: int = 12000):
        if not isinstance(text, str):
            return False, "input_not_text"
        if len(text) > max_chars:
            return False, "input_too_long"
        if "\x00" in text:
            return False, "nul_byte"
        return True, "ok"

class SandboxMobile:
    def normalize(self, text: str) -> str:
        # Conservative normalization only: preserve case, punctuation and accents.
        return text.replace("\r\n", "\n").replace("\r", "\n")

class Phase0:
    def validate_logits(self, logits):
        import torch
        return bool(torch.isfinite(logits).all().item())

class COF:
    """Simple bounded hot-store lifecycle: ACTIVE -> COLD -> EVICTED."""
    def __init__(self, capacity: int = 256):
        from collections import OrderedDict
        self.capacity = capacity
        self.store = OrderedDict()
    def touch(self, key: str, value):
        self.store[key] = value
        self.store.move_to_end(key)
        while len(self.store) > self.capacity:
            self.store.popitem(last=False)
    def get(self, key: str):
        value = self.store.get(key)
        if key in self.store:
            self.store.move_to_end(key)
        return value

class ADNEmbAuditor:
    def fingerprint(self, payload: bytes) -> str:
        return hashlib.sha256(payload).hexdigest()

class HLCTCImmunity:
    def allow(self, finite: bool, input_ok: bool):
        return bool(finite and input_ok)

class MetaSpace:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.prev_hash = "0" * 64
        if self.path.exists():
            try:
                lines = self.path.read_text(encoding="utf-8").splitlines()
                if lines:
                    self.prev_hash = json.loads(lines[-1])["hash"]
            except Exception:
                self.prev_hash = "0" * 64
    def record(self, event: dict):
        body = {"time": time.time(), "event": event, "prev_hash": self.prev_hash}
        raw = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        row = dict(body, hash=digest)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.prev_hash = digest

class NUCLEUS6:
    """Local prototype of the six ARCH supervisory/integrity functions.

    This is not a distributed PKI/quorum implementation. It provides input
    inspection, sandbox normalization, numerical checks, bounded state,
    hashing/audit and final policy arbitration.
    """
    def __init__(self, audit_path: str | Path):
        self.tsn = TSNCore()
        self.sandbox = SandboxMobile()
        self.phase0 = Phase0()
        self.cof = COF()
        self.adn = ADNEmbAuditor()
        self.hltc_n = HLCTCImmunity()
        self.meta = MetaSpace(audit_path)

    def prepare(self, text: str):
        ok, reason = self.tsn.inspect(text)
        if not ok:
            self.meta.record({"stage":"TSN-Core","allow":False,"reason":reason})
            raise ValueError(reason)
        text = self.sandbox.normalize(text)
        return text

    def verify(self, logits, input_ok: bool):
        finite = self.phase0.validate_logits(logits)
        allow = self.hltc_n.allow(finite, input_ok)
        self.meta.record({"stage":"NUCLEUS-6","finite":finite,"input_ok":input_ok,"allow":allow})
        if not allow:
            raise RuntimeError("NUCLEUS-6 rejected non-finite or invalid runtime state")
        return True
