"""
Conservative natural-language query cleanup and code-alias expansion for BM25.

Applies ONLY to BM25 query tokenization when explicitly enabled. Dense BGE
embeddings, reranking, RRF contracts, and LLM prompts continue to receive the
raw unmodified user query, and indexed BM25 documents remain unchanged (zero
re-indexing required).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from app.services.rag.file_detector import ALL_SPECIAL_FILENAMES, SUPPORTED_EXTENSION_NAMES
from app.services.search.bm25_service import tokenize_code

DEFAULT_EXPANSION_TERM_WEIGHT = 0.35

# Generic conversational / scaffold verbs that create false-positive IDF matches
# in source code (e.g., `implemented` -> `NotImplementedError`, `configured` ->
# `isAuthConfigured`) when a query already contains concrete domain terms.
_NL_SCAFFOLD_WORDS = frozenset(
    {
        "built",
        "codebase",
        "configured",
        "defined",
        "describe",
        "described",
        "does",
        "exist",
        "exists",
        "explain",
        "explained",
        "find",
        "give",
        "handle",
        "handled",
        "handles",
        "handling",
        "implement",
        "implemented",
        "implementing",
        "implements",
        "locate",
        "located",
        "look",
        "looks",
        "made",
        "make",
        "makes",
        "project",
        "render",
        "rendered",
        "rendering",
        "renders",
        "show",
        "stored",
        "stores",
        "tell",
        "work",
        "working",
        "works",
        "write",
        "written",
    }
)

# Exact-symbol / path guards so technical lookups never get rewritten or diluted.
_BACKTICK_RE = re.compile(r"`[^`]+`")
_FUNC_CALL_RE = re.compile(
    r"\b[A-Za-z_][A-Za-z0-9_]*(?:\s*\(\s*\)|(?!(?:\((?:e?s)\)(?![A-Za-z0-9_])))\()"
)
_SNAKE_OR_CONST_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b")
_CAMEL_CASE_RE = re.compile(r"\b[a-z]+[a-z0-9]*[A-Z][A-Za-z0-9]*\b")
_PASCAL_CASE_RE = re.compile(r"\b(?:(?:[A-Z][a-z0-9]+){2,}|[A-Z]{2,}[a-z0-9]+)[A-Za-z0-9]*\b")
_DOTTED_CODE_OR_PATH_RE = re.compile(
    r"(?:[A-Za-z0-9_.\-\[\]]+[/\\][A-Za-z0-9_.\-\[\]]+)"
    r"|(?:\b[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*)"
)
_EXT_PATTERN = "|".join(re.escape(ext) for ext in SUPPORTED_EXTENSION_NAMES)
_SPECIAL_PATTERN = "|".join(
    re.escape(name) for name in sorted(ALL_SPECIAL_FILENAMES, key=lambda s: (-len(s), s))
)
_EXPLICIT_FILE_RE = re.compile(
    rf"(?:\b[A-Za-z0-9_.\-\[\]]+\.(?:{_EXT_PATTERN})\b)|(?:\b(?:{_SPECIAL_PATTERN})\b)",
    re.IGNORECASE,
)

# Concept-scoped domain alias rules: `(trigger_tokens, alias_tokens)`.
# Aliases are standard software/framework terms emitted only at reduced weight
# and only when every trigger token in a group (single or compound) matches.
_CONCEPT_ALIAS_RULES: tuple[tuple[frozenset[str], tuple[str, ...]], ...] = (
    # Authentication / OAuth / session flows
    (
        frozenset({"authentication"}),
        ("auth", "oauth", "nextauth", "session", "jwt", "login", "providers"),
    ),
    (
        frozenset({"oauth"}),
        ("auth", "nextauth", "session", "providers", "callbacks"),
    ),
    (
        frozenset({"login"}),
        ("auth", "signin", "session", "providers"),
    ),
    (
        frozenset({"authorization"}),
        ("auth", "bearer", "secret", "session", "middleware"),
    ),
    # Database / persistence / configuration
    (
        frozenset({"database"}),
        ("db", "sql", "sqlalchemy", "engine", "sessionlocal", "database_url", "postgres", "sqlite"),
    ),
    (
        frozenset({"database", "configured"}),
        ("config", "settings", "env"),
    ),
    (
        frozenset({"database", "configuration"}),
        ("config", "settings", "env"),
    ),
    (
        frozenset({"database", "connection"}),
        ("engine", "sessionlocal", "create_engine", "database_url", "config", "settings"),
    ),
    (
        frozenset({"configuration"}),
        ("config", "settings", "env"),
    ),
    (
        frozenset({"environment"}),
        ("env", "config", "settings"),
    ),
    # UI component / rendering queries
    (
        frozenset({"component"}),
        ("tsx", "jsx", "react", "props"),
    ),
    (
        frozenset({"renders"}),
        ("component", "tsx", "jsx", "react", "page"),
    ),
    (
        frozenset({"rendering"}),
        ("component", "tsx", "jsx", "react", "page"),
    ),
    (
        frozenset({"ui"}),
        ("component", "tsx", "jsx", "react", "page"),
    ),
    (
        frozenset({"interface", "component"}),
        ("ui", "tsx", "page"),
    ),
    (
        frozenset({"interface", "renders"}),
        ("component", "ui", "tsx", "page"),
    ),
    (
        frozenset({"user", "interface"}),
        ("component", "ui", "tsx", "page"),
    ),
    (
        frozenset({"frontend"}),
        ("tsx", "next", "react", "component"),
    ),
    # Error handling / API / indexing concepts
    (
        frozenset({"endpoint"}),
        ("router", "fastapi", "api"),
    ),
    (
        frozenset({"endpoints"}),
        ("router", "fastapi", "api"),
    ),
    (
        frozenset({"exception"}),
        ("raise", "error", "httpexception", "logger"),
    ),
    (
        frozenset({"exceptions"}),
        ("raise", "error", "httpexception", "logger"),
    ),
    (
        frozenset({"error", "handling"}),
        ("exception", "httpexception", "logger"),
    ),
    # Parameter / payload / schema / argument concepts
    (
        frozenset({"parameters"}),
        ("param", "query", "path", "body", "schema", "basemodel", "config", "settings"),
    ),
    (
        frozenset({"parameter"}),
        ("param", "query", "path", "body", "schema", "basemodel", "config", "settings"),
    ),
    (
        frozenset({"payload"}),
        ("body", "schema", "basemodel", "request", "field"),
    ),
    (
        frozenset({"schema"}),
        ("basemodel", "field", "pydantic", "request", "response"),
    ),
    (
        frozenset({"arguments"}),
        ("args", "kwargs", "def", "param"),
    ),
    (
        frozenset({"inputs"}),
        ("input", "param", "query", "body", "schema", "features"),
    ),
)


@dataclass(frozen=True)
class BM25QueryPlan:
    raw_query: str
    bypassed: bool
    bypass_reason: str | None
    base_tokens: tuple[str, ...]
    kept_tokens: tuple[str, ...]
    removed_tokens: tuple[str, ...]
    expanded_aliases: tuple[str, ...]
    term_weights: dict[str, float]


def has_exact_symbol_or_file_reference(query: str) -> str | None:
    """
    Return a non-empty bypass reason if `query` contains explicit file paths,
    special filenames, backticked code, API routes, or code identifiers
    (`func()`, `snake_case`, `camelCase`, `PascalCase`, `dotted.attr`).
    """
    if not query or not query.strip():
        return "empty"
    if _BACKTICK_RE.search(query):
        return "backticked_symbol"
    if _EXPLICIT_FILE_RE.search(query):
        return "explicit_file"
    if _DOTTED_CODE_OR_PATH_RE.search(query):
        return "path_or_dotted_ref"
    if _SNAKE_OR_CONST_RE.search(query):
        return "snake_case_symbol"
    if _CAMEL_CASE_RE.search(query):
        return "camel_case_symbol"
    if _PASCAL_CASE_RE.search(query):
        return "pascal_case_symbol"
    if _FUNC_CALL_RE.search(query):
        return "function_call"
    return None


def prepare_bm25_query(
    query: str,
    *,
    enabled: bool = True,
    alias_weight: float = DEFAULT_EXPANSION_TERM_WEIGHT,
) -> BM25QueryPlan:
    """
    Build a deterministic BM25 token-weight plan for `query`.

    - When `enabled=False`, or when `query` is empty / short / contains exact
      symbols or file references, returns exact `tokenize_code(query)` counts.
    - When `enabled=True` on a pure natural-language query:
      1. Strips generic scaffold verbs only when >= 1 domain token remains.
      2. Adds narrowly scoped software/code aliases at reduced `alias_weight`
         using triggers matched on the raw tokenized NL terms.
    """
    base_tokens = tokenize_code(query)
    raw_counts = Counter(base_tokens)
    raw_weights = {tok: float(cnt) for tok, cnt in raw_counts.items()}

    if not enabled or not base_tokens:
        return BM25QueryPlan(
            raw_query=query,
            bypassed=True,
            bypass_reason="disabled" if enabled is False else "empty_tokens",
            base_tokens=tuple(base_tokens),
            kept_tokens=tuple(base_tokens),
            removed_tokens=(),
            expanded_aliases=(),
            term_weights=raw_weights,
        )

    bypass_reason = has_exact_symbol_or_file_reference(query)
    if bypass_reason is not None:
        return BM25QueryPlan(
            raw_query=query,
            bypassed=True,
            bypass_reason=bypass_reason,
            base_tokens=tuple(base_tokens),
            kept_tokens=tuple(base_tokens),
            removed_tokens=(),
            expanded_aliases=(),
            term_weights=raw_weights,
        )

    # Very short queries (single meaningful token) must not be stripped.
    unique_base = set(base_tokens)
    kept_tokens = [tok for tok in base_tokens if tok not in _NL_SCAFFOLD_WORDS]
    removed_tokens = [tok for tok in base_tokens if tok in _NL_SCAFFOLD_WORDS]

    if not kept_tokens or len(base_tokens) <= 1:
        kept_tokens = list(base_tokens)
        removed_tokens = []

    term_weights: dict[str, float] = {tok: float(cnt) for tok, cnt in Counter(kept_tokens).items()}

    # Preserve compound cues before scaffold words like "configured" are dropped
    # (e.g. "database ... configured" still expands "config"/"settings").
    clamped_alias_weight = max(0.05, min(1.0, float(alias_weight)))
    expanded_aliases: list[str] = []
    seen_aliases: set[str] = set()

    for triggers, aliases in _CONCEPT_ALIAS_RULES:
        if triggers.issubset(unique_base):
            for alias in aliases:
                alias_tok = alias.strip().lower()
                if not alias_tok or alias_tok in term_weights or alias_tok in seen_aliases:
                    continue
                seen_aliases.add(alias_tok)
                expanded_aliases.append(alias_tok)
                term_weights[alias_tok] = clamped_alias_weight

    return BM25QueryPlan(
        raw_query=query,
        bypassed=False,
        bypass_reason=None,
        base_tokens=tuple(base_tokens),
        kept_tokens=tuple(kept_tokens),
        removed_tokens=tuple(removed_tokens),
        expanded_aliases=tuple(expanded_aliases),
        term_weights=term_weights,
    )
