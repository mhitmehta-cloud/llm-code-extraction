#!/usr/bin/env python3

import json
import traceback
from pathlib import Path
from fastapi import FastAPI

from repo_reader import read_repo
from parser import parse
from chunk_embed import embed


app = FastAPI(title="LLM Extract API (single-config in-process pipeline)")

def load_config() -> dict:
    cfg_path = Path("config.json")
    if not cfg_path.exists():
        raise FileNotFoundError("config.json not found in current directory")
    return json.loads(cfg_path.read_text(encoding="utf-8"))

@app.on_event("startup")
def startup_event():
    try:
        config = load_config()

        read_repo(config)
        parse(config)
        embed(config)

    except Exception as e:
        tb = traceback.format_exc()
        raise RuntimeError(f"Pipeline failed during startup: {e}\n{tb}") from e

    from router import router as extract_router
    app.include_router(extract_router, prefix="")
