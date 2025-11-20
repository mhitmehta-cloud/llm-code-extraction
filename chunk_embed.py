#!/usr/bin/env python3

from pathlib import Path
import json
from typing import List, Dict, Any, Optional
import numpy as np
from sentence_transformers import SentenceTransformer

_MODEL_CACHE: Dict[str, SentenceTransformer] = {}

def load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))

def save_json(obj: Any, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

def slice_lines(text: str, start: Optional[int], end: Optional[int]) -> str:
    lines = text.splitlines()
    if start is None:
        s_idx = 0
    else:
        s_idx = max(0, start - 1)  # convert to 0-index
    e_idx = len(lines) if end is None else min(len(lines), end)
    if s_idx >= e_idx:
        return ""
    return "\n".join(lines[s_idx:e_idx])

def split_text(text: str, max_chars: int, overlap: int) -> List[str]:
    if max_chars <= 0:
        raise ValueError("max_chars must be > 0")
    if len(text) <= max_chars:
        return [text]

    chunks: List[str] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + max_chars, n)
        chunks.append(text[start:end])
        if end == n:
            break
        start = max(end - overlap, 0)

    return chunks

def make_chunks(parsed: Dict[str, Any], max_chars: int, overlap: int) -> List[Dict[str, Any]]:
    repo_root = Path(parsed["repo"])
    chunks: List[Dict[str, Any]] = []

    for entry in parsed.get("entries", []) or []:
        rel = entry.get("path")
        if not rel:
            continue
        full_path = repo_root / rel
        try:
            source = full_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue

        found_method = False
        for cls in entry.get("classes", []) or []:
            for m in cls.get("methods", []) or []:
                found_method = True
                snippet = slice_lines(source, m.get("start_line"), m.get("end_line"))
                if not snippet.strip():
                    snippet = source

                for i, part in enumerate(split_text(snippet, max_chars, overlap)):
                    chunks.append({
                        "source_path": rel,
                        "class": cls.get("name"),
                        "method": m.get("name"),
                        "part_index": i,
                        "text": part,
                        "start_line": m.get("start_line"),
                        "end_line": m.get("end_line"),
                    })

        if not found_method:
            for i, part in enumerate(split_text(source, max_chars, overlap)):
                chunks.append({
                    "source_path": rel,
                    "class": None,
                    "method": None,
                    "part_index": i,
                    "text": part,
                })

    return chunks

def embed_texts(texts: List[str], model_name: str) -> np.ndarray:
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    model = _MODEL_CACHE[model_name]
    emb = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return emb / norms

def embed(config: dict) -> Path:
    ec = config["embedder"]

    parsed_path = Path(ec["parsed"])
    outdir = Path(ec["outdir"])
    outdir.mkdir(parents=True, exist_ok=True)

    max_chars = int(ec.get("max_chars", 3000))
    overlap = int(ec.get("overlap", 200))
    model_name = ec.get("model", "all-MiniLM-L6-v2")

    parsed = load_json(parsed_path)

    chunks = make_chunks(parsed, max_chars, overlap)
    save_json(chunks, outdir / "chunks.json")

    texts = [c["text"] for c in chunks]
    if not texts:
        return outdir

    embeddings = embed_texts(texts, model_name)
    np.save(str(outdir / "embeddings.npy"), embeddings)

    id_map = {
        str(i): {
            "source_path": c.get("source_path"),
            "class": c.get("class"),
            "method": c.get("method"),
            "part_index": c.get("part_index"),
            "start_line": c.get("start_line"),
            "end_line": c.get("end_line"),
        }
        for i, c in enumerate(chunks)
    }
    save_json(id_map, outdir / "id_map.json")

    return outdir