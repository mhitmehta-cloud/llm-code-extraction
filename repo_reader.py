#!/usr/bin/env python3

from pathlib import Path
import subprocess
from typing import List, Dict, Set
from utils import save_json

def clone_repo(git_url: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_name = Path(git_url.rstrip("/")).stem  # handles "repo" and "repo.git"
    dest = out_dir / repo_name
    if dest.exists():
        return dest
    cmd = ["git", "clone", "--depth", "1", git_url, str(dest)]
    subprocess.run(cmd, check=True)
    return dest

def list_files(repo_path: Path, exts: Set[str]) -> List[Path]:

    results = [p.relative_to(repo_path) for p in repo_path.rglob("*") if p.is_file() and p.suffix.lower() in exts]
    results.sort()
    return results

def guess_language(ext: str) -> str:
    mapping = {
        ".java": "Java",
        ".yml": "YAML",
        ".yaml": "YAML",
        ".sql": "SQL",
        ".md": "Markdown",
        ".xml": "XML",
        ".json": "JSON",
    }
    return mapping.get(ext.lower(), "Other")

def gather_metadata(repo_path: Path, exts: Set[str]) -> Dict:
    files = list_files(repo_path, exts)
    out_files = []
    for rel in files:
        full = repo_path / rel
        text = full.read_text(encoding="utf-8", errors="replace")
        size = full.stat().st_size

        lines = text.count("\n") + (0 if text == "" or text.endswith("\n") else 1)
        out_files.append({
            "path": str(rel),
            "language": guess_language(rel.suffix),
            "size_bytes": size,
            "lines": lines
        })
    return {
        "repo_root": str(repo_path.resolve()),
        "file_count": len(out_files),
        "files": out_files
    }

def read_repo(config: Dict) -> Path:
    rr = config.get("repo_reader", {})
    repo_url = rr["repo"]
    outdir = Path(rr.get("outdir"))
    exts = set(rr.get("exts"))
    exts = {("." + e.lstrip(".")).lower() for e in exts}
    outjson = rr.get("outjson")

    repo_path = clone_repo(repo_url, outdir)
    meta = gather_metadata(repo_path, exts)
    save_json(meta, outdir / repo_path.name / outjson)
    return repo_path
