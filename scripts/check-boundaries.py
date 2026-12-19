#!/usr/bin/env python3
"""Mechanical boundary lint encoding AGENTS.md Hard Boundaries."""

from __future__ import annotations

import ast
import pathlib
import re
import sys
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src" / "hardened_doc_rag"
VERIFY_HARNESS = (
    ROOT / ".agents" / "skills" / "verify-hardened-doc-rag" / "scripts" / "verify_postgres.py"
)

BANNED_FRAMEWORK_PREFIXES = ("langchain", "llama_index", "pydantic_ai")
WEB_FRAMEWORKS = {"fastapi", "starlette", "chainlit", "uvicorn"}
FRAMEWORK_FREE_PATHS = {
    pathlib.Path("src/hardened_doc_rag") / name
    for name in ("types.py", "config.py", "corpus.py", "query_engine.py", "access.py", "providers.py")
}
# list_domains is the one sanctioned cross-domain read: it enumerates the domain catalog.
ALLOWED_UNSCOPED_FUNCTIONS = {"list_domains"}
DOMAIN_CATALOG_SQL = re.compile(
    r"^\s*select\s+distinct\s+domain\s+from\s+document_chunks\b", re.IGNORECASE
)
PARAM_SQL = r"(?:%s|%\([A-Za-z_]\w*\)s|\$\d+)"
SQL_STATEMENT_START_SQL = re.compile(
    r"^\s*(SELECT|INSERT|DELETE|UPDATE|TRUNCATE|COPY|MERGE|WITH)\b", re.IGNORECASE
)
SCOPED_TABLE_SQL = re.compile(r"\b(?:doc_staging|document_chunks)\b", re.IGNORECASE)
INSERT_SCOPED_SQL = re.compile(
    r'\bINSERT\s+INTO\s+(?:(?:"?[A-Za-z_]\w*"?\.)?)"?(doc_staging|document_chunks)"?\b'
    r"(?:\s*\(([^)]*)\))?",
    re.IGNORECASE,
)
STAGING_CLEANUP_SQL = re.compile(
    r'^\s*DELETE\s+FROM\s+(?:(?:"?[A-Za-z_]\w*"?\.)?)"?document_chunks"?\s+'
    r"WHERE\s+staging_id\s*=\s*%s\s*$",
    re.IGNORECASE,
)
PROFILE_PREDICATE_SQL = re.compile(
    rf"\bprofile\s*=\s*(?:ANY\s*\(\s*{PARAM_SQL}\s*\)|{PARAM_SQL}|'[^']*')", re.IGNORECASE
)
DOMAIN_PREDICATE_SQL = re.compile(
    rf"\bdomain\s*(?:=\s*(?:ANY\s*\(\s*{PARAM_SQL}\s*\)|{PARAM_SQL}|'[^']*')|in\s*\()",
    re.IGNORECASE,
)
OPTIONAL_NULL_FILTER_SQL = re.compile(
    rf"\(\s*{PARAM_SQL}(?:::\w+)?\s+is\s+null\s+or\s+"
    rf"(?P<column>[A-Za-z_][\w.]*)\s*=\s*{PARAM_SQL}\s*\)",
    re.IGNORECASE,
)
OR_TOKEN_SQL = re.compile(r"\bOR\b", re.IGNORECASE)
PLACEHOLDER_SQL = re.compile(r"\{(\w+)\}")
AssignmentEvent = tuple[int, int, str, bool]


@dataclass(frozen=True, slots=True)
class SqlSite:
    lineno: int
    sql: str
    function: str | None
    trusted_builder_vars: frozenset[str]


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


def _is_filter_builder_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_build_filter_where"
    )


def _target_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, ast.Tuple | ast.List):
        return [name for element in target.elts for name in _target_names(element)]
    return []


def _append_assignment_events(
    node: ast.AST,
    targets: list[ast.AST],
    from_builder: bool,
    events: list[AssignmentEvent],
) -> None:
    for target in targets:
        for name in _target_names(target):
            events.append((node.lineno, node.col_offset, name, from_builder))


def _collect_assignment_events(
    node: ast.AST, events: list[AssignmentEvent], *, allow_builder: bool
) -> None:
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef):
        return
    if isinstance(node, ast.Assign):
        _append_assignment_events(
            node,
            list(node.targets),
            allow_builder and _is_filter_builder_call(node.value),
            events,
        )
    elif isinstance(node, ast.AnnAssign) and node.value is not None:
        _append_assignment_events(
            node,
            [node.target],
            allow_builder and _is_filter_builder_call(node.value),
            events,
        )
    elif isinstance(node, ast.AugAssign | ast.NamedExpr | ast.For | ast.AsyncFor):
        _append_assignment_events(node, [node.target], False, events)
    elif isinstance(node, ast.With | ast.AsyncWith):
        optional_vars = [
            item.optional_vars for item in node.items if item.optional_vars is not None
        ]
        _append_assignment_events(node, optional_vars, False, events)
    for child in ast.iter_child_nodes(node):
        _collect_assignment_events(child, events, allow_builder=False)


def _assignment_events(
    function_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[AssignmentEvent, ...]:
    events: list[AssignmentEvent] = []
    for statement in function_node.body:
        _collect_assignment_events(statement, events, allow_builder=True)
    events.sort(key=lambda event: (event[0], event[1]))
    return tuple(events)


def _trusted_vars_at(
    events: tuple[AssignmentEvent, ...], position: tuple[int, int]
) -> frozenset[str]:
    latest: dict[str, bool] = {}
    for lineno, col_offset, name, from_builder in events:
        if (lineno, col_offset) >= position:
            break
        latest[name] = from_builder
    return frozenset(name for name, from_builder in latest.items() if from_builder)


def _joined_str_template(node: ast.JoinedStr) -> str:
    parts: list[str] = []
    for value in node.values:
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            parts.append(value.value)
        elif isinstance(value, ast.FormattedValue):
            expr = value.value
            parts.append(f"{{{expr.id}}}" if isinstance(expr, ast.Name) else "{placeholder}")
    return "".join(parts)


def sql_sites(path: pathlib.Path) -> list[SqlSite]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[SqlSite] = []
    frames: list[tuple[str, tuple[AssignmentEvent, ...]]] = []

    def record(lineno: int, col_offset: int, sql: str) -> None:
        if SCOPED_TABLE_SQL.search(sql) is None:
            return
        function, events = frames[-1] if frames else (None, ())
        trusted = _trusted_vars_at(events, (lineno, col_offset))
        found.append(SqlSite(lineno, sql, function, trusted))

    class _Visitor(ast.NodeVisitor):
        def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            frames.append((node.name, _assignment_events(node)))
            self.generic_visit(node)
            frames.pop()

        visit_FunctionDef = _visit_function
        visit_AsyncFunctionDef = _visit_function

        def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
            record(node.lineno, node.col_offset, _joined_str_template(node))

        def visit_Constant(self, node: ast.Constant) -> None:
            if isinstance(node.value, str):
                record(node.lineno, node.col_offset, node.value)

    _Visitor().visit(tree)
    return found


def _has_token(text: str, token: str) -> bool:
    return re.search(rf"\b{re.escape(token)}\b", text, re.IGNORECASE) is not None


def _sanitize_sql(sql: str) -> str:
    parts: list[str] = []
    index = 0
    length = len(sql)
    while index < length:
        char = sql[index]
        if char in {"'", '"'}:
            end = _skip_sql_quoted(sql, index, char)
            parts.append("''" if char == "'" else sql[index:end])
            index = end
            continue
        if sql.startswith("--", index):
            newline = sql.find("\n", index + 2)
            if newline < 0:
                break
            parts.append("\n")
            index = newline + 1
            continue
        if sql.startswith("/*", index):
            end = sql.find("*/", index + 2)
            index = length if end < 0 else end + 2
            parts.append(" ")
            continue
        parts.append(char)
        index += 1
    return "".join(parts)


def _skip_sql_quoted(sql: str, index: int, quote: str) -> int:
    index += 1
    length = len(sql)
    while index < length:
        if sql[index] == quote:
            if index + 1 < length and sql[index + 1] == quote:
                index += 2
                continue
            return index + 1
        index += 1
    return length


def _top_level_where_clause(sql: str) -> str:
    depth = 0
    index = 0
    length = len(sql)
    while index < length:
        char = sql[index]
        if char == '"':
            index = _skip_sql_quoted(sql, index, char)
            continue
        if char == "(":
            depth += 1
            index += 1
            continue
        if char == ")":
            depth = max(0, depth - 1)
            index += 1
            continue
        if depth == 0 and (char.isalpha() or char == "_"):
            end = index + 1
            while end < length and (sql[end].isalnum() or sql[end] == "_"):
                end += 1
            if sql[index:end].upper() == "WHERE":
                return sql[end:].strip()
            index = end
            continue
        index += 1
    return ""


def _find_matching_paren(sql: str, open_index: int) -> int:
    depth = 0
    index = open_index
    length = len(sql)
    while index < length:
        char = sql[index]
        if char == '"':
            index = _skip_sql_quoted(sql, index, char)
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return -1


def _mask_subqueries(sql: str) -> str:
    parts: list[str] = []
    index = 0
    length = len(sql)
    while index < length:
        char = sql[index]
        if char == '"':
            end = _skip_sql_quoted(sql, index, char)
            parts.append(sql[index:end])
            index = end
            continue
        if char == "(":
            end = _find_matching_paren(sql, index)
            if end < 0:
                parts.append(char)
                index += 1
                continue
            inner = sql[index + 1 : end]
            if re.search(r"\bSELECT\b", inner, re.IGNORECASE):
                parts.append(" ")
            else:
                parts.append("(" + _mask_subqueries(inner) + ")")
            index = end + 1
            continue
        parts.append(char)
        index += 1
    return "".join(parts)


def _scoped_table_inside_parentheses(sql: str) -> bool:
    depth = 0
    index = 0
    length = len(sql)
    while index < length:
        char = sql[index]
        if char == "(":
            depth += 1
            index += 1
            continue
        if char == ")":
            depth = max(0, depth - 1)
            index += 1
            continue
        if char.isalpha() or char == "_":
            end = index + 1
            while end < length and (sql[end].isalnum() or sql[end] == "_"):
                end += 1
            if depth > 0 and sql[index:end].lower() in {"doc_staging", "document_chunks"}:
                return True
            index = end
            continue
        index += 1
    return False


def _insert_violations(location: str, where_function: str, statement: str) -> list[str]:
    violations: list[str] = []
    for match in INSERT_SCOPED_SQL.finditer(statement):
        table = match.group(1).lower()
        columns = (match.group(2) or "").lower()
        missing = [name for name in ("profile", "domain") if not _has_token(columns, name)]
        if missing:
            violations.append(
                f"{location}: INSERT into {table}{where_function} missing {', '.join(missing)} "
                "column; filter by profile and domain"
            )
    return violations


def _scope_predicates_valid(site: SqlSite, statement: str, where_raw: str) -> bool:
    optional_filters = list(OPTIONAL_NULL_FILTER_SQL.finditer(where_raw))
    optional_columns = {match.group("column").lower() for match in optional_filters}
    where_without_optional = OPTIONAL_NULL_FILTER_SQL.sub("", where_raw)
    visible = _mask_subqueries(where_without_optional)
    if OR_TOKEN_SQL.search(visible) is not None:
        return False
    if PROFILE_PREDICATE_SQL.search(visible) is None:
        return False
    if site.function in ALLOWED_UNSCOPED_FUNCTIONS and DOMAIN_CATALOG_SQL.match(statement):
        return True
    return DOMAIN_PREDICATE_SQL.search(visible) is not None or "domain" in optional_columns


def _statement_violations(rel: pathlib.Path, site: SqlSite, statement: str) -> list[str]:
    statement_match = SQL_STATEMENT_START_SQL.match(statement)
    if statement_match is None or SCOPED_TABLE_SQL.search(statement) is None:
        return []
    verb = statement_match.group(1).upper()
    location = f"{rel}:{site.lineno}"
    where_function = f" in {site.function}" if site.function else ""
    violations = _insert_violations(location, where_function, statement)
    if verb == "INSERT":
        return violations

    placeholders = set(PLACEHOLDER_SQL.findall(statement))
    if "where_sql" in placeholders:
        if "where_sql" not in site.trusted_builder_vars:
            violations.append(
                f"{location}: retrieval SQL{where_function} uses where_sql without "
                "_build_filter_where; assign where_sql from _build_filter_where to filter "
                "by profile and domain"
            )
        return violations

    if STAGING_CLEANUP_SQL.match(statement):
        return violations

    if _scoped_table_inside_parentheses(statement):
        violations.append(
            f"{location}: scoped table{where_function} appears inside a subquery or CTE; "
            "filter by profile and domain at the top level"
        )
        return violations

    where_raw = _top_level_where_clause(statement)
    if not where_raw:
        violations.append(
            f"{location}: SQL on scoped table{where_function} has no WHERE clause; "
            "filter by profile and domain"
        )
        return violations

    if _scope_predicates_valid(site, statement, where_raw):
        return violations

    violations.append(
        f"{location}: unscoped SQL on scoped table{where_function}; "
        "filter by profile and domain"
    )
    return violations


def sql_violations(rel: pathlib.Path, site: SqlSite) -> list[str]:
    sanitized = _sanitize_sql(site.sql)
    statements = [part.strip() for part in sanitized.split(";") if part.strip()]
    violations: list[str] = []
    for statement in statements:
        violations.extend(_statement_violations(rel, site, statement))
    return violations


def _python_files() -> list[pathlib.Path]:
    files = list(sorted(SRC_DIR.rglob("*.py")))
    if VERIFY_HARNESS.is_file():
        files.append(VERIFY_HARNESS)
    return files


def main() -> int:
    violations: list[str] = []
    for py_file in _python_files():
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
        for site in sql_sites(py_file):
            violations.extend(sql_violations(rel, site))

    if violations:
        for item in violations:
            print(f"BOUNDARY VIOLATION: {item}", file=sys.stderr)
        return 1

    print("boundary lint passed (0 violations)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
