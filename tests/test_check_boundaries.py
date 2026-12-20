"""Regression tests for the SQL scope lint in scripts/check-boundaries.py."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check-boundaries.py"
REL = pathlib.Path("src/hardened_doc_rag/corpus.py")


def _load_lint() -> Any:
    spec = importlib.util.spec_from_file_location("check_boundaries", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


LINT = _load_lint()


def _site(
    sql: str,
    *,
    function: str | None = None,
    trusted: frozenset[str] = frozenset(),
) -> Any:
    return LINT.SqlSite(
        lineno=196,
        sql=sql,
        function=function,
        trusted_builder_vars=trusted,
    )


def test_rejects_past_unscoped_adjacent_page_sql() -> None:
    sql = """
SELECT chunk_id, doc_id, page_number, domain, has_table, content
FROM document_chunks
WHERE profile = %s
  AND doc_id = %s
  AND page_number = ANY(%s)
ORDER BY page_number ASC, chunk_index ASC;
"""

    assert LINT.sql_violations(REL, _site(sql))


def test_rejects_past_unscoped_staging_select_and_delete() -> None:
    select_sql = """
SELECT page_number, file_sha256, status
FROM doc_staging
WHERE profile = %s AND doc_id = %s
"""
    delete_sql = "DELETE FROM doc_staging WHERE profile = %s AND doc_id = %s"

    assert LINT.sql_violations(REL, _site(select_sql))
    assert LINT.sql_violations(REL, _site(delete_sql))


def test_accepts_scoped_and_exact_cleanup_sql() -> None:
    scoped = "SELECT count(*) FROM document_chunks WHERE profile = %s AND domain = %s"
    optional_domain = (
        "SELECT * FROM document_chunks "
        "WHERE profile = %s AND (%s::text IS NULL OR domain = %s)"
    )
    cleanup = "DELETE FROM document_chunks WHERE staging_id = %s"

    assert LINT.sql_violations(REL, _site(scoped)) == []
    assert LINT.sql_violations(REL, _site(optional_domain)) == []
    assert LINT.sql_violations(REL, _site(cleanup)) == []


def test_accepts_param_variants_and_or_inside_subquery() -> None:
    cases = [
        "SELECT * FROM document_chunks WHERE profile = ANY(%s) AND domain = %(domain)s",
        "SELECT * FROM document_chunks WHERE profile = $1 AND domain = $2",
        "SELECT * FROM document_chunks WHERE profile = %s AND domain = %s "
        "AND doc_id IN (SELECT doc_id FROM other WHERE a = %s OR b = %s)",
    ]

    for sql in cases:
        assert LINT.sql_violations(REL, _site(sql)) == [], sql


def test_rejects_or_combined_scope_and_loose_cleanup() -> None:
    cases = [
        "SELECT * FROM document_chunks WHERE profile = %s OR domain = %s",
        "SELECT * FROM document_chunks WHERE domain = %s OR profile = %s",
        "SELECT * FROM document_chunks WHERE profile = %s AND domain = %s OR doc_id = %s",
        "SELECT * FROM document_chunks WHERE profile = %s AND (domain = %s OR doc_id = %s)",
        "DELETE FROM document_chunks WHERE doc_id = %s AND staging_id = %s",
        "SELECT * FROM document_chunks WHERE staging_id = %s",
        "UPDATE document_chunks SET content = %s WHERE staging_id = %s",
    ]

    for sql in cases:
        assert LINT.sql_violations(REL, _site(sql)), sql


def test_rejects_comment_string_multistatement_and_subquery_bypasses() -> None:
    cases = [
        "SELECT * FROM document_chunks WHERE doc_id = %s -- profile = %s AND domain = %s",
        "SELECT * FROM document_chunks WHERE note = 'profile = %s AND domain = %s'",
        "SELECT * FROM doc_staging; "
        "SELECT * FROM document_chunks WHERE profile = %s AND domain = %s",
        "SELECT * FROM document_chunks "
        "WHERE doc_id IN (SELECT doc_id FROM other WHERE profile = %s AND domain = %s)",
        "TRUNCATE document_chunks",
        "COPY document_chunks FROM STDIN",
        "WITH x AS (SELECT * FROM doc_staging) "
        "SELECT * FROM x WHERE profile = %s AND domain = %s",
        "MERGE INTO doc_staging USING other ON other.id = doc_staging.id "
        "WHEN MATCHED THEN DELETE",
    ]

    for sql in cases:
        assert LINT.sql_violations(REL, _site(sql)), sql


def test_rejects_subquery_only_where_and_unqualified_table_spellings() -> None:
    cases = [
        "DELETE FROM doc_staging USING (SELECT 1 WHERE profile = %s AND domain = %s) x",
        "UPDATE document_chunks SET content = (SELECT 1 WHERE profile = %s AND domain = %s)",
        'SELECT * FROM public."document_chunks" WHERE doc_id = %s',
        'SELECT * FROM "doc_staging" WHERE doc_id = %s',
        "SELECT * FROM other, document_chunks WHERE other.id = document_chunks.chunk_id",
    ]

    for sql in cases:
        assert LINT.sql_violations(REL, _site(sql)), sql


def test_placeholder_where_sql_requires_trusted_builder_assignment() -> None:
    template = "SELECT * FROM document_chunks WHERE {where_sql}"

    assert LINT.sql_violations(REL, _site(template, trusted=frozenset({"where_sql"}))) == []
    assert LINT.sql_violations(REL, _site(template))
    assert LINT.sql_violations(REL, _site(template, trusted=frozenset({"other"})))


def test_list_domains_exemption_requires_profile_scoped_catalog_select() -> None:
    catalog = (
        "SELECT DISTINCT domain\nFROM document_chunks\n"
        "WHERE profile = %s\nORDER BY domain ASC"
    )
    unscoped_catalog = "SELECT DISTINCT domain\nFROM document_chunks\nORDER BY domain ASC"
    insert = "INSERT INTO doc_staging (doc_id, page_number) VALUES (%s, %s)"

    assert LINT.sql_violations(REL, _site(catalog, function="list_domains")) == []
    assert LINT.sql_violations(REL, _site(unscoped_catalog, function="list_domains"))
    assert LINT.sql_violations(REL, _site(insert, function="list_domains"))


def test_sql_sites_tracks_builder_assignment_and_reassignment(tmp_path: pathlib.Path) -> None:
    source = tmp_path / "sample.py"
    source.write_text(
        "\n".join(
            [
                "def trusted(profile, filters):",
                "    where_sql, params = _build_filter_where(profile, filters)",
                '    return f"SELECT * FROM document_chunks WHERE {where_sql}", params',
                "",
                "def reassigned(profile, filters):",
                "    where_sql, params = _build_filter_where(profile, filters)",
                '    where_sql = "1 = 1"',
                '    return f"SELECT * FROM document_chunks WHERE {where_sql}", params',
                "",
                "def conditional(profile, filters, condition):",
                "    if condition:",
                "        where_sql, params = _build_filter_where(profile, filters)",
                "    else:",
                '        where_sql, params = "1 = 1", []',
                '    return f"SELECT * FROM document_chunks WHERE {where_sql}", params',
                "",
                "def quoted_table():",
                '    return "SELECT * FROM public.\\"document_chunks\\" WHERE doc_id = %s"',
                "",
            ]
        ),
        encoding="utf-8",
    )

    sites = {site.function: site for site in LINT.sql_sites(source)}

    assert LINT.sql_violations(REL, sites["trusted"]) == []
    assert "where_sql" not in sites["reassigned"].trusted_builder_vars
    assert LINT.sql_violations(REL, sites["reassigned"])
    assert "where_sql" not in sites["conditional"].trusted_builder_vars
    assert LINT.sql_violations(REL, sites["conditional"])
    assert LINT.sql_violations(REL, sites["quoted_table"])
