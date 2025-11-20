#!/usr/bin/env python3

from pathlib import Path
import json
from typing import Optional, List, Dict
import javalang
from utils import save_json

def load_metadata(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))

def extract_preceding_comment(source_lines: List[str], node_pos: int, lookback: int = 10) -> Optional[str]:
    if not node_pos or node_pos <= 1:
        return None

    start_idx = max(0, node_pos - 1 - lookback)
    lines = source_lines[start_idx: node_pos - 1]
    comment_block: List[str] = []

    for raw in reversed(lines):
        s = raw.strip()
        if s == "":
            if comment_block:
                comment_block.insert(0, "")
            else:
                continue
        elif s.startswith(("//", "/*", "/**")):
            comment_block.insert(0, raw.rstrip())
        else:
            break

    return "\n".join(comment_block) if comment_block else None

def parse_java_file(repo_root: Path, rel_path: Path) -> Dict:
    full = repo_root / rel_path
    if not full.exists():
        return {"path": str(rel_path), "error": "file_not_found"}

    text = full.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    try:
        tree = javalang.parse.parse(text)
    except javalang.parser.JavaSyntaxError as e:
        return {"path": str(rel_path), "error": f"parse_error: {e}"}
    except Exception as e:
        return {"path": str(rel_path), "error": f"unexpected_parse_error: {e}"}

    result: Dict = {"path": str(rel_path), "classes": []}

    for t in getattr(tree, "types", []) or []:
        cls_name = getattr(t, "name", "<anon>")
        cls_entry: Dict = {
            "name": cls_name,
            "type": t.__class__.__name__,
            "methods": []
        }
        if getattr(t, "position", None):
            cls_entry["decl_line"] = t.position[0]

        for m in getattr(t, "methods", []) or []:
            modifiers = " ".join(getattr(m, "modifiers", []) or [])
            ret = getattr(m, "return_type", None)
            if ret is None:
                ret_type = "void"
            else:
                ret_type = getattr(ret, "name", str(ret))

            params = []
            for p in getattr(m, "parameters", []) or []:
                pname = getattr(p, "name", "")
                ptype = getattr(getattr(p, "type", None), "name", str(getattr(p, "type", "")))
                params.append(f"{ptype} {pname}")

            signature = f"{modifiers} {ret_type} {m.name}({', '.join(params)})".strip()
            start_line = m.position[0] if getattr(m, "position", None) else None

            end_line = None
            if getattr(m, "body", None):
                last_pos = None
                for node in m.body:
                    if getattr(node, "position", None):
                        last_pos = node.position[0]
                end_line = last_pos or start_line

            comment = extract_preceding_comment(lines, start_line) if start_line else None

            cls_entry["methods"].append({
                "name": m.name,
                "signature": signature,
                "start_line": start_line,
                "end_line": end_line,
                "comment": comment
            })

        result["classes"].append(cls_entry)

    return result

def parse(config: Dict) -> Path:
    pconf = config["parser"]
    metadata_path = Path(pconf["metadata"])
    out_path = Path(pconf["out"])

    metadata = load_metadata(metadata_path)
    repo_root = Path(pconf.get("repo_root") or metadata["repo_root"])
    java_files = [f["path"] for f in metadata.get("files", []) if f["path"].endswith(".java")]

    parsed = {"repo": str(repo_root), "files_parsed": 0, "entries": []}
    for rel in java_files:
        entry = parse_java_file(repo_root, Path(rel))
        parsed["entries"].append(entry)
        parsed["files_parsed"] += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_json(parsed, out_path)
    return out_path
