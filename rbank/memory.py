"""ReasoningBank memory store.

Following the paper / official code:
  * an *experience* = (task query, judged label, up to 3 memory items)
  * retrieval is query-to-query: embed the new task, cosine-similarity against stored task queries,
    take top-k experiences (paper default k=1) and inject their memory items
  * consolidation = simple append (no merging / pruning)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, asdict, field
from typing import List, Optional

import numpy as np


@dataclass
class MemoryItem:
    title: str
    description: str
    content: str

    def render(self) -> str:
        return f"## {self.title}\n{self.description}\n{self.content}"


@dataclass
class Experience:
    idx: int
    query: str
    task_type: str
    label: str  # "success" | "failure"  (judged label, NOT necessarily the true outcome)
    items: List[MemoryItem] = field(default_factory=list)
    raw: Optional[str] = None  # for the trajectory-exemplar (Synapse-style) baseline


ITEM_RE = re.compile(
    r"##\s*Title[:\s]*(?P<title>.+?)\s*##\s*Description[:\s]*(?P<desc>.+?)\s*##\s*Content[:\s]*(?P<content>.+?)(?=(#\s*Memory Item|##\s*Title|\Z))",
    re.S | re.I,
)


def parse_memory_items(text: str, max_items: int = 3) -> List[MemoryItem]:
    items = []
    for m in ITEM_RE.finditer(text):
        t, d, c = (m.group("title").strip(), m.group("desc").strip(), m.group("content").strip())
        c = re.sub(r"\s*#\s*Memory Item\s*$", "", c).strip()
        if t and c:
            items.append(MemoryItem(t[:120], d[:300], c[:600]))
        if len(items) >= max_items:
            break
    return items


# ---------------------------------------------------------------- embedders
class SentenceEmbedder:
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer

        self.m = SentenceTransformer(model, device="cpu")  # keep the GPU for the LLM

    def __call__(self, texts: List[str]) -> np.ndarray:
        return np.asarray(self.m.encode(texts, normalize_embeddings=True), dtype=np.float32)


class HashEmbedder:
    """Bag-of-words hashing embedder; no downloads. Used in tests / as fallback."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def __call__(self, texts: List[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z]+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-8)


# ---------------------------------------------------------------- bank
class MemoryBank:
    def __init__(self, embedder, path: Optional[str] = None):
        self.embedder = embedder
        self.path = path
        self.exps: List[Experience] = []
        self.emb = np.zeros((0, 0), dtype=np.float32)
        if path and os.path.exists(path):
            self.load(path)

    def __len__(self):
        return len(self.exps)

    def n_items(self) -> int:
        return sum(len(e.items) if e.raw is None else 1 for e in self.exps)

    def add(self, exp: Experience):
        v = self.embedder([exp.query])
        self.emb = v if self.emb.size == 0 else np.vstack([self.emb, v])
        self.exps.append(exp)
        if self.path:
            self.save(self.path)

    def retrieve(self, query: str, k: int = 1, exclude_type: Optional[str] = None) -> List[Experience]:
        if not self.exps or k <= 0:
            return []
        q = self.embedder([query])[0]
        sims = self.emb @ q
        order = np.argsort(-sims)
        out = []
        for i in order:
            e = self.exps[int(i)]
            if exclude_type is not None and e.task_type == exclude_type:
                continue  # cross-type transfer test: forbid same-type memories
            out.append(e)
            if len(out) >= k:
                break
        return out

    def save(self, path: str):
        with open(path, "w") as f:
            for e in self.exps:
                f.write(json.dumps(asdict(e)) + "\n")

    def load(self, path: str):
        with open(path) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    d["items"] = [MemoryItem(**it) for it in d["items"]]
                    self.exps.append(Experience(**d))
        if self.exps:
            self.emb = self.embedder([e.query for e in self.exps])


def render_memories(exps: List[Experience]) -> str:
    blocks = []
    for e in exps:
        if e.raw is not None:  # trajectory exemplar baseline
            blocks.append(f"### Past example (task: {e.query})\n{e.raw}")
        else:
            blocks.extend(it.render() for it in e.items)
    return "\n\n".join(blocks)
