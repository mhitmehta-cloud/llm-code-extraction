#!/usr/bin/env python3

from pathlib import Path
import os
import json
import time
from typing import Dict, Any, List, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
import jsonschema

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

router = APIRouter()

DEFAULT_CONFIG_PATH = Path("config.json")

def load_global_config(cfg_path: str | None = None) -> Dict[str, Any]:
    if cfg_path:
        cfg_file = Path(cfg_path)
    else:
        cfg_env = os.environ.get("REPO_READER_CONFIG")
        cfg_file = Path(cfg_env) if cfg_env else DEFAULT_CONFIG_PATH

    if not cfg_file.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_file}")
    return json.loads(cfg_file.read_text(encoding="utf-8"))

class ExtractRequest(BaseModel):
    query: str

EMBED_MODEL_DEFAULT = "all-MiniLM-L6-v2"
DEFAULT_TOPK = 8
_MODEL_CACHE: Dict[str, SentenceTransformer] = {}

def _get_sentence_transformer(model_name: str) -> SentenceTransformer:
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]

def load_embeddings_and_metadata(repo_dir: Path) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str,Any]]:
    emb_path = repo_dir / "embeddings.npy"
    chunks_path = repo_dir / "chunks.json"
    id_map_path = repo_dir / "id_map.json"

    if not emb_path.exists() or not chunks_path.exists() or not id_map_path.exists():
        raise FileNotFoundError("embeddings.npy, chunks.json or id_map.json not found in repo_dir.")

    emb = np.load(emb_path)
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    id_map = json.loads(id_map_path.read_text(encoding="utf-8"))
    return emb, chunks, id_map

def embed_query(query: str, model_name: str = EMBED_MODEL_DEFAULT) -> np.ndarray:
    model = _get_sentence_transformer(model_name)
    emb = model.encode([query], convert_to_numpy=True)[0]
    norm = np.linalg.norm(emb)
    if norm == 0:
        return emb
    return emb / norm

def retrieve_topk(query: str, repo_dir: Path, topk: int = DEFAULT_TOPK, embed_model: str = EMBED_MODEL_DEFAULT):
    emb_matrix, chunks, id_map = load_embeddings_and_metadata(repo_dir)
    qv = embed_query(query, model_name=embed_model)
    sims = emb_matrix @ qv  # dot product; embeddings should already be normalized
    idxs = np.argsort(sims)[::-1][:topk]
    results = [{"score": float(sims[i]), "chunk": chunks[i]["text"], "meta": id_map.get(str(i), {})} for i in idxs]
    return results

def assemble_prompt(retrieved: List[Dict[str,Any]], prompt_header: str, prompt_instructions: str,
                    schema: Dict[str,Any], repo_name: str = "repo", repo_url: str = "", max_context_chars: int = 15000) -> str:
    schema_str = json.dumps(schema)
    header = prompt_header.replace("{schema}", schema_str)
    instr = prompt_instructions or ""

    blocks: List[str] = []
    total = 0
    for i, r in enumerate(retrieved):
        meta = r.get("meta", {})
        snippet = r.get("chunk", "")
        meta_parts = []
        if meta.get("source_path"):
            meta_parts.append(f"path: {meta['source_path']}")
        if meta.get("class"):
            meta_parts.append(f"class: {meta['class']}")
        if meta.get("method"):
            meta_parts.append(f"method: {meta['method']}")
        if meta.get("start_line") is not None:
            meta_parts.append(f"lines: {meta.get('start_line')}-{meta.get('end_line')}")
        header_meta = " | ".join(meta_parts) if meta_parts else "path: unknown"
        block = f"--- SNIPPET {i+1} ---\n{header_meta}\n{snippet}\n"
        if total + len(block) > max_context_chars:
            break
        blocks.append(block)
        total += len(block)

    prompt_parts = [
        header,
        instr,
        f"Repository: name={repo_name}, url={repo_url}",
        "\n".join(blocks),
        "\nNow output ONLY the JSON following the schema."
    ]
    return "\n".join([p for p in prompt_parts if p])

def call_chatgroq_with_humanmessage(prompt: str, model: str = "llama-3.1-8b-instant",
                                    temperature: float = 0.0, max_tokens: int = 1200) -> str:
    client = ChatGroq(model=model, temperature=temperature, max_tokens=max_tokens)  # type: ignore[name-defined]

    try:
        resp = client.invoke([HumanMessage(content=prompt)])
        text_out = resp.content.strip()
    except Exception as e:
        try:
            Path.cwd().joinpath("llm_raw_output.txt").write_text(f"LLM call failed: {e}", encoding="utf-8")
        except Exception:
            pass
        raise RuntimeError(f"LLM invocation failed: {e}")

    try:
        Path.cwd().joinpath("llm_raw_output.txt").write_text(text_out, encoding="utf-8")
    except Exception:
        pass

    return text_out

def validate_json(obj: Dict[str,Any], schema: Dict[str,Any]):
    jsonschema.validate(instance=obj, schema=schema)

@router.get("/extract")
def extract(query: str = Query(..., description="Search query for the extractor")):
    try:
        cfg_all = load_global_config()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load config.json: {e}")

    extractor_conf = cfg_all.get("extractor", {})
    embedder_conf = cfg_all.get("embedder", {})
    parser_conf = cfg_all.get("parser", {})

    out_path = parser_conf.get("out") or parser_conf.get("metadata")
    repo_dir = Path(out_path).parent if out_path else Path("./workdir/SakilaProject")
    if not repo_dir.exists():
        raise HTTPException(status_code=400, detail=f"repo_dir does not exist: {repo_dir}")

    topk = int(extractor_conf.get("topk", DEFAULT_TOPK))
    llm_model = extractor_conf.get("model", "llama-3.1-8b-instant")
    temperature = float(extractor_conf.get("temperature", 0.0))
    max_tokens = int(extractor_conf.get("max_tokens", 1200))
    max_context_chars = int(extractor_conf.get("max_context_chars", 15000))
    embed_model = embedder_conf.get("model", EMBED_MODEL_DEFAULT)

    try:
        retrieved = retrieve_topk(query, repo_dir, topk=topk, embed_model=embed_model)
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {e}")

    if not retrieved:
        raise HTTPException(status_code=400, detail="No chunks retrieved; ensure embeddings and chunks exist in repo_dir.")

    prompt_header = extractor_conf.get("prompt_header", "")
    prompt_instructions = extractor_conf.get("prompt_instructions", "")
    schema = extractor_conf.get("extraction_schema", {})

    prompt = assemble_prompt(retrieved,
                             prompt_header=prompt_header,
                             prompt_instructions=prompt_instructions,
                             schema=schema,
                             repo_name=repo_dir.name,
                             repo_url=str(repo_dir),
                             max_context_chars=max_context_chars)
    try:
        (repo_dir / "llm_prompt.txt").write_text(prompt, encoding="utf-8")
    except Exception:
        pass

    start = time.time()
    try:
        raw_text = call_chatgroq_with_humanmessage(prompt, model=llm_model, temperature=temperature, max_tokens=max_tokens)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM invocation failed: {e}")

    first = raw_text.find("{")
    last = raw_text.rfind("}")
    if first == -1 or last == -1:
        try:
            (repo_dir / "llm_raw_output.txt").write_text(raw_text, encoding="utf-8")
        except Exception:
            pass
        raise HTTPException(status_code=500, detail="LLM output does not contain a JSON object. Raw saved to llm_raw_output.txt")

    json_text = raw_text[first:last+1]
    try:
        parsed = json.loads(json_text)
    except Exception as e:
        try:
            (repo_dir / "llm_raw_output.txt").write_text(raw_text, encoding="utf-8")
        except Exception:
            pass
        raise HTTPException(status_code=500, detail=f"Failed to parse JSON from LLM output: {e}")

    try:
        validate_json(parsed, schema)
    except Exception as e:
        try:
            (repo_dir / "llm_raw_output.txt").write_text(raw_text, encoding="utf-8")
            (repo_dir / "llm_parsed.json").write_text(json.dumps(parsed, indent=2), encoding="utf-8")
        except Exception:
            pass
        raise HTTPException(status_code=500, detail=f"JSON failed schema validation: {e}. Raw and parsed saved for debugging.")

    out_path = repo_dir / "extracted_knowledge.json"
    try:
        out_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save extracted knowledge: {e}")

    duration = time.time() - start
    return {
        "status": "ok",
        "took_seconds": round(duration, 2),
        "result": parsed
    }
