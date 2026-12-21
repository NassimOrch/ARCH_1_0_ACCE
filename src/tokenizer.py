from __future__ import annotations
import json
from pathlib import Path
from typing import Iterable

SPECIAL = ["<pad>", "<unk>", "<bos>", "<eos>"]

class DynamicCharTokenizer:
    """Unicode-character output tokenizer; no BPE/WordPiece vocabulary.

    The dynamic token itself is built by the neural model from causal
    character, subword-prefix, word-prefix, HME-context and meta features.
    """
    def __init__(self, characters: list[str]):
        self.tokens = SPECIAL + [c for c in characters if c not in SPECIAL]
        self.stoi = {c: i for i, c in enumerate(self.tokens)}
        self.itos = list(self.tokens)
        self.pad_id, self.unk_id, self.bos_id, self.eos_id = range(4)
        self.space_id = self.stoi.get(" ", self.unk_id)

    @classmethod
    def from_texts(cls, texts: Iterable[str]):
        chars = sorted(set("".join(texts)))
        return cls(chars)

    @classmethod
    def load(cls, path: str | Path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls(data["characters"])
        return tok

    def save(self, path: str | Path):
        chars = [c for c in self.tokens if c not in SPECIAL]
        Path(path).write_text(json.dumps({
            "format": "ARCH-DynamicCharTokenizer-v1",
            "characters": chars,
            "special_tokens": SPECIAL,
            "vocab_size": len(self.tokens),
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        ids = [self.stoi.get(ch, self.unk_id) for ch in text]
        if add_bos:
            ids.insert(0, self.bos_id)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        out = []
        for idx in ids:
            idx = int(idx)
            if idx < 0 or idx >= len(self.itos):
                continue
            token = self.itos[idx]
            if skip_special and token in SPECIAL:
                continue
            out.append(token)
        return "".join(out)
