#!/usr/bin/env python3
"""Mechanical boundary lint encoding AGENTS.md Hard Boundaries."""

from __future__ import annotations

import ast
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src" / "hardened_doc_rag"

BANNED_FRAMEWORK_PREFIXES = ("langchain", "llama_index", "pydantic_ai")
WEB_FRAMEWORKS = {"fastapi", "starlette", "chainlit", "uvicorn"}
FRAMEWORK_FREE_PATHS = {
    pathlib.Path("src/hardened_doc_rag") / name
    for name in ("types.py", "config.py", "corpus.py", "query_engine.py", "access.py", "providers.py")
}


def _is_banned_framework(mod: str) -> bool:
    return any(mod == prefix or mod.startswith(f"{prefix}_") for prefix in BANNED_FRAMEWORK_PREFIXES)


def imported_top_modules(path: pathlib.Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name.split(".")[0]))
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.append((node.lineno, node.module.split(".")[0]))
    return found


def main() -> int:
    violations: list[str] = []
    for py_file in sorted(SRC_DIR.rglob("*.py")):
        rel = py_file.relative_to(ROOT)
        for lineno, mod in imported_top_modules(py_file):
            if _is_banned_framework(mod):
                violations.append(
                    f"{rel}:{lineno}: banned RAG framework import '{mod}' "
                    "(AGENTS.md Hard Boundary #1: use native LLM SDKs directly)"
                )
            if rel in FRAMEWORK_FREE_PATHS and mod in WEB_FRAMEWORKS:
                violations.append(
                    f"{rel}:{lineno}: web/UI framework import '{mod}' inside core module '{rel}' "
                    "(keep core domain modules framework-free)"
                )

    if violations:
        for item in violations:
            print(f"BOUNDARY VIOLATION: {item}", file=sys.stderr)
        return 1

    print("boundary lint passed (0 violations)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
