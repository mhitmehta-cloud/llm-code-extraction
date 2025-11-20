#!/usr/bin/env python3

from pathlib import Path
import json

def save_json(obj: dict, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")