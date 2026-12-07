"""
Bounded, deterministic cross-stack evidence expansion for RAG retrieval.

Traces verified source-code relationships across frontend UI pages/components,
HTTP client calls, backend router endpoints, and backend service implementations
using repository-scoped indexed chunks (works both with and without a DB).
"""

from __future__ import annotations

import json
import logging
import posixpath
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.services.rag.file_detector import normalize_repo_path

logger = logging.getLogger(__name__)

_HTTP_METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS")

_FETCH_OR_AXIOS_RE = re.compile(
    r"""(?<![\w$.])(?:fetch\s*\(\s*([`'"])(.*?)\1(?:\s*,\s*\{([^}]*)\})?"""
    r"""|axios\.(get|post|put|patch|delete|head|options)\s*\(\s*([`'"])(.*?)\5"""
    r"""|axios\s*\(\s*\{([^}]*)\}\s*\))""",
    re.IGNORECASE | re.DOTALL,
)

_OBJ_METHOD_RE = re.compile(
    r"""\bmethod\s*:\s*['"]([A-Za-z]+)['"]""",
    re.IGNORECASE,
)

_OBJ_URL_RE = re.compile(
    r"""\burl\s*:\s*([`'"])(.*?)\1""",
    re.IGNORECASE | re.DOTALL,
)

_INCLUDE_ROUTER_RE = re.compile(
    r"""include_router\s*\(\s*([A-Za-z_][\w.]*)\s*(?:,\s*[^)]*?\bprefix\s*=\s*['"]([^'"]+)['"])?""",
    re.DOTALL,
)

_PY_ROUTE_DECORATOR_RE = re.compile(
    r"""@(?:[A-Za-z_][\w]*)\.(get|post|put|patch|delete|head|options)\s*\(\s*['"]([^'"]*)['"]"""
    r"""[\s\S]{0,250}?\b(?:async\s+)?def\s+([A-Za-z_][\w]*)""",
    re.IGNORECASE,
)

_PY_IMPORT_FROM_RE = re.compile(
    r"""^\s*from\s+([A-Za-z_][\w.]*)\s+import\s+([^\n#\\]+(?:\([^)]*\))?)""",
    re.MULTILINE,
)

_DEPENDS_RE = re.compile(
    r"""([A-Za-z_][\w]*)\s*:\s*([A-Za-z_][\w]*)\s*=\s*Depends\(\s*([A-Za-z_][\w]*)\s*\)"""
)

_TS_IMPORT_RE = re.compile(
    r"""import\s+(?:type\s+)?(?:\{([^}]+)\}|([A-Za-z_$][\w$]*))\s+from\s+['"]([^'"]+)['"]"""
)

_NEXT_LINK_HREF_RE = re.compile(
    r"""<Link\b[^>]*\bhref\s*=\s*(?:\{([`'"])(.*?)\1\}|(['"])(.*?)\3)""",
    re.DOTALL,
)

_CROSS_STACK_QUERY_CUE_RE = re.compile(
    r"""(?:\bfrontend\b|\bbackend\b|\bendpoint\b|\broute\b|\brouter\b|\bapi\b|"""
    r"""\bend[- ]to[- ]end\b|\bflow\b|\btrace\b|\bpage\b|\bcard\b|\bsearch\s+bar\b|"""
    r"""\bcommunicate\b|\bupstream\b|\bfails?\b|\byfinance\b|\bsentiment\b|\bprediction\b)""",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CrossStackEdge:
    """Verified or probable cross-stack relationship edge discovered in source chunks."""

    repository_id: str
    source_file: str
    source_line_range: tuple[int, int] | None
    source_symbol: str
    target_file: str
    target_line_range: tuple[int, int] | None
    target_symbol: str
    relationship_type: str
    evidence: str
    verification_status: str  # "verified" | "probable" | "unverified"
    confidence: float


@dataclass(frozen=True)
class CrossStackExpansionResult:
    """Result of bounded cross-stack expansion."""

    payload: dict[str, Any]
    edges: tuple[CrossStackEdge, ...] = ()
    excluded_edges: tuple[tuple[CrossStackEdge, str], ...] = ()
    verified_count: int = 0
    probable_count: int = 0
    rejected_count: int = 0
    added_count: int = 0
    elapsed_ms: float = 0.0


def _empty_payload() -> dict[str, Any]:
    return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}


def _line_span(meta: dict[str, Any] | None) -> tuple[int, int] | None:
    if not isinstance(meta, dict):
        return None
    try:
        s = int(meta.get("start_line") or 0)
        e = int(meta.get("end_line") or 0)
        if s >= 1 and e >= s:
            return (s, e)
    except (TypeError, ValueError):
        pass
    return None


def normalize_http_path_for_retrieval(raw_url: str) -> str | None:
    """
    Normalize a frontend URL/template expression into a canonical route pattern
    suitable for matching against backend route decorators.

    Preserves path structure while safely stripping absolute development origins
    (e.g. `http://localhost:8000`) and normalizing dynamic template parameters
    (`${...}`, `:param`, `<param>`) to `{param}`.
    """
    if not raw_url:
        return None
    cleaned = raw_url.strip()
    if not cleaned:
        return None

    # Strip absolute origin (e.g. http://localhost:8000 or https://example.com)
    cleaned = re.sub(r"^https?://[^/\s`'\"?]+", "", cleaned, flags=re.IGNORECASE)
    # Strip leading template origin variable like `${API_BASE_URL}/stock/...`
    cleaned = re.sub(r"^\$\{[^}]+\}", "", cleaned)
    # Strip query string and fragment
    cleaned = cleaned.split("?", 1)[0].split("#", 1)[0].strip()
    if not cleaned:
        return None

    # Normalize JS template expressions, Express :param, Flask <param> -> {param}
    cleaned = re.sub(r"\$\{[^}]+\}", "{param}", cleaned)
    cleaned = re.sub(r":([A-Za-z_][A-Za-z0-9_]*)", "{param}", cleaned)
    cleaned = re.sub(r"<(?:\w+:)?([A-Za-z_][A-Za-z0-9_]*)>", "{param}", cleaned)
    cleaned = re.sub(r"\{[A-Za-z_][A-Za-z0-9_]*\}", "{param}", cleaned)

    cleaned = re.sub(r"/+", "/", cleaned)
    if not cleaned.startswith("/"):
        cleaned = "/" + cleaned
    if len(cleaned) > 1:
        cleaned = cleaned.rstrip("/")
    return cleaned


def route_paths_match_for_retrieval(client_path: str, backend_path: str) -> bool:
    """
    Deterministically match a normalized frontend request path against a normalized
    backend route path. Requires equal segment count and at least one literal segment
    match for multi-segment routes to prevent false positives.
    """
    c_norm = normalize_http_path_for_retrieval(client_path)
    b_norm = normalize_http_path_for_retrieval(backend_path)
    if not c_norm or not b_norm:
        return False

    c_segs = [s for s in c_norm.split("/") if s]
    b_segs = [s for s in b_norm.split("/") if s]
    if len(c_segs) != len(b_segs) or not c_segs:
        return False

    literal_matches = 0
    for cs, bs in zip(c_segs, b_segs):
        if cs == "{param}" or bs == "{param}":
            continue
        if cs.lower() != bs.lower():
            return False
        literal_matches += 1

    # Require at least one literal segment match (never match pure wildcard paths)
    return literal_matches >= 1


def extract_http_calls_from_chunk(doc: str) -> list[tuple[str, str]]:
    """Extract `(http_method, normalized_path)` pairs from a JS/TS chunk."""
    if not doc:
        return []
    calls: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for match in _FETCH_OR_AXIOS_RE.finditer(doc):
        method = "GET"
        raw_url = ""
        if match.group(2) is not None:
            # fetch(url, opts?)
            raw_url = match.group(2)
            opts = match.group(3) or ""
            m_match = _OBJ_METHOD_RE.search(opts)
            if m_match:
                method = m_match.group(1).upper()
        elif match.group(4) is not None:
            # axios.get(url)
            method = match.group(4).upper()
            raw_url = match.group(6) or ""
        elif match.group(7) is not None:
            # axios({ url, method })
            body = match.group(7)
            u_match = _OBJ_URL_RE.search(body)
            if u_match:
                raw_url = u_match.group(2)
            m_match = _OBJ_METHOD_RE.search(body)
            if m_match:
                method = m_match.group(1).upper()

        norm_path = normalize_http_path_for_retrieval(raw_url)
        if norm_path and method in _HTTP_METHODS:
            item = (method, norm_path)
            if item not in seen:
                seen.add(item)
                calls.append(item)
    return calls


class CrossStackExpander:
    """
    Bounded 2-hop cross-stack evidence expander operating over repository-scoped
    indexed chunks.
    """

    def __init__(
        self,
        search_service: Any,
        *,
        max_extra_chunks: int = 4,
        max_hops: int = 2,
    ) -> None:
        self.search_service = search_service
        self.max_extra_chunks = max(1, int(max_extra_chunks))
        self.max_hops = max(1, min(2, int(max_hops)))

    @staticmethod
    def should_expand(
        *,
        question: str,
        intent: str,
        response_intent: str,
        arch_primary_intent: str = "",
    ) -> bool:
        if response_intent in {
            "data_flow_trace",
            "debugging",
            "architecture_dependency",
            "change_impact",
        }:
            return True
        if arch_primary_intent in {"execution_flow", "data_flow", "api_service", "apis", "mixed"}:
            return True
        if intent in {"code", "architecture", "debugging"} and _CROSS_STACK_QUERY_CUE_RE.search(
            question or ""
        ):
            return True
        return False

    def expand(
        self,
        *,
        repository_name: str,
        repository_id: str | None,
        question: str,
        primary_payload: dict[str, Any],
        intent: str = "code",
        response_intent: str = "code",
    ) -> CrossStackExpansionResult:
        t0 = time.perf_counter()
        if self.search_service is None or not hasattr(
            self.search_service, "retrieve_by_files_payload"
        ):
            return CrossStackExpansionResult(payload=_empty_payload())

        p_ids = (primary_payload.get("ids") or [[]])[0]
        p_docs = (primary_payload.get("documents") or [[]])[0]
        p_metas = (primary_payload.get("metadatas") or [[]])[0]
        if not p_ids or len(p_ids) != len(p_docs) or len(p_ids) != len(p_metas):
            return CrossStackExpansionResult(payload=_empty_payload())

        repo_scope_id = repository_id or repository_name
        indexed_files = self._get_indexed_files(repository_name, repository_id)
        if not indexed_files:
            return CrossStackExpansionResult(payload=_empty_payload())

        file_cache: dict[str, list[tuple[str, str, dict[str, Any], float]]] = {}
        existing_ids = {str(cid) for cid in p_ids if cid}
        edges: list[CrossStackEdge] = []
        excluded_edges: list[tuple[CrossStackEdge, str]] = []
        rejected_count = 0
        # Pending candidates: cid -> (cid, doc, meta, dist, edge, score)
        pending_by_cid: dict[str, tuple[str, str, dict[str, Any], float, CrossStackEdge, float]] = {}

        q_tokens = {
            tok
            for tok in re.findall(r"[a-z0-9_]{3,}", (question or "").lower())
            if tok not in {"the", "and", "for", "with", "when", "does", "what", "which", "how", "are", "from", "into"}
        }

        def _score_candidate(edge: CrossStackEdge, doc: str, base_score: float) -> float:
            target_text = f"{edge.target_file} {edge.target_symbol} {doc[:300]}".lower()
            overlap = sum(1 for t in q_tokens if t in target_text)
            rel_bonus = {
                "fe_http_to_be_route": 4.0,
                "ui_component_to_parent_page": 3.5,
                "be_route_to_be_service": 3.0,
                "be_service_to_caller_route": 3.5,
                "ui_link_to_page": 2.5,
            }.get(edge.relationship_type, 1.0)
            return base_score + rel_bonus + min(overlap * 0.75, 3.0)

        def _add_candidate(
            cid: str,
            doc: str,
            meta: dict[str, Any],
            dist: float,
            edge: CrossStackEdge,
            base_score: float = 0.0,
        ) -> bool:
            nonlocal rejected_count
            if edge.verification_status == "unverified":
                rejected_count += 1
                excluded_edges.append((edge, "unverified"))
                return False
            # Enforce strict repository isolation
            chunk_repo = str(meta.get("repository_id") or "").strip()
            if repository_id and chunk_repo and chunk_repo != repository_id:
                rejected_count += 1
                excluded_edges.append((edge, "repo_mismatch"))
                return False
            edges.append(edge)
            if cid in existing_ids:
                excluded_edges.append((edge, "already_in_primary"))
                return False
            score = _score_candidate(edge, doc, base_score)
            marked_meta = dict(meta)
            marked_meta["_cross_stack_verified"] = edge.verification_status == "verified"
            marked_meta["_cross_stack_rel"] = edge.relationship_type
            prev = pending_by_cid.get(cid)
            if prev is None or score > prev[5]:
                pending_by_cid[cid] = (cid, doc, marked_meta, dist, edge, score)
            return True

        ts_aliases = self._load_ts_aliases(
            repository_name, repository_id, indexed_files, file_cache
        )

        # Hop 1: Inspect primary chunks for cross-stack links
        hop1_route_chunks: list[tuple[str, str, dict[str, Any]]] = []
        primary_files_norm = {
            normalize_repo_path(str((m or {}).get("file_path") or "")).lower()
            for m in p_metas
            if isinstance(m, dict)
        }

        # 1A. Frontend HTTP calls -> Backend Route Handler
        fe_http_chunks = [
            (str(cid), str(doc), dict(meta))
            for cid, doc, meta in zip(p_ids, p_docs, p_metas)
            if isinstance(meta, dict)
            and normalize_repo_path(str(meta.get("file_path") or "")).lower().endswith(
                (".ts", ".tsx", ".js", ".jsx")
            )
            and extract_http_calls_from_chunk(str(doc))
        ]
        if fe_http_chunks:
            routes_index = self._build_backend_routes_index(
                repository_name, repository_id, indexed_files, file_cache
            )
            for fe_cid, fe_doc, fe_meta in fe_http_chunks:
                fe_fp = normalize_repo_path(str(fe_meta.get("file_path") or ""))
                fe_sym = str(fe_meta.get("symbol_name") or "")
                for method, norm_path in extract_http_calls_from_chunk(fe_doc):
                    matched_routes = [
                        rt
                        for rt in routes_index
                        if rt["method"] == method
                        and route_paths_match_for_retrieval(norm_path, rt["full_path"])
                    ]
                    if len(matched_routes) == 1:
                        rt = matched_routes[0]
                        rt_chunk = self._pick_handler_chunk(
                            repository_name,
                            repository_id,
                            rt["file_path"],
                            rt["handler_name"],
                            file_cache,
                        )
                        if rt_chunk is not None:
                            r_cid, r_doc, r_meta, r_dist = rt_chunk
                            edge = CrossStackEdge(
                                repository_id=repo_scope_id,
                                source_file=fe_fp,
                                source_line_range=_line_span(fe_meta),
                                source_symbol=fe_sym,
                                target_file=rt["file_path"],
                                target_line_range=_line_span(r_meta),
                                target_symbol=rt["handler_name"],
                                relationship_type="fe_http_to_be_route",
                                evidence=f"{method} {norm_path} -> {rt['full_path']}",
                                verification_status="verified",
                                confidence=0.95,
                            )
                            _add_candidate(r_cid, r_doc, r_meta, min(r_dist, 0.15), edge)
                            hop1_route_chunks.append((r_cid, r_doc, r_meta))
                    elif len(matched_routes) > 1:
                        rejected_count += 1

        # 1B. Frontend Page <-> Component & <Link href> navigation
        fe_chunks = [
            (str(cid), str(doc), dict(meta))
            for cid, doc, meta in zip(p_ids, p_docs, p_metas)
            if isinstance(meta, dict)
            and normalize_repo_path(str(meta.get("file_path") or "")).lower().endswith(
                (".ts", ".tsx", ".js", ".jsx")
            )
        ]
        # Reverse UI: Evaluate all relevant parent-page relationships without stopping
        # prematurely at the first match; prefer HTTP-calling components and dynamic/
        # partially-retrieved pages.
        if fe_chunks:
            fe_rev_candidates = sorted(
                fe_chunks,
                key=lambda item: 0 if extract_http_calls_from_chunk(item[1]) else 1,
            )
            seen_comp_syms: set[str] = set()
            for fe_cid, fe_doc, fe_meta in fe_rev_candidates:
                fe_fp = normalize_repo_path(str(fe_meta.get("file_path") or ""))
                fe_sym = str(fe_meta.get("symbol_name") or "")
                if not fe_sym or fe_fp.lower().endswith("page.tsx"):
                    continue
                if "components/" not in fe_fp.lower():
                    continue
                has_http = bool(extract_http_calls_from_chunk(fe_doc))
                has_link = bool(_NEXT_LINK_HREF_RE.search(fe_doc))
                if not (has_http or has_link):
                    continue
                if fe_sym in seen_comp_syms:
                    continue
                seen_comp_syms.add(fe_sym)
                parent_matches = self._find_parent_pages_for_component(
                    repository_name,
                    repository_id,
                    component_file=fe_fp,
                    component_symbol=fe_sym,
                    indexed_files=indexed_files,
                    ts_aliases=ts_aliases,
                    cache=file_cache,
                )
                for p_cid, p_doc, p_meta, p_dist in parent_matches:
                    p_fp = normalize_repo_path(str(p_meta.get("file_path") or ""))
                    if p_cid in existing_ids:
                        continue
                    bonus = (3.0 if has_http else 0.0) + (
                        2.0 if ("[" in p_fp or p_fp.lower() in primary_files_norm) else 0.0
                    )
                    edge = CrossStackEdge(
                        repository_id=repo_scope_id,
                        source_file=fe_fp,
                        source_line_range=_line_span(fe_meta),
                        source_symbol=fe_sym,
                        target_file=p_fp,
                        target_line_range=_line_span(p_meta),
                        target_symbol=str(p_meta.get("symbol_name") or ""),
                        relationship_type="ui_component_to_parent_page",
                        evidence=f"Parent page imports and renders <{fe_sym}>",
                        verification_status="verified",
                        confidence=0.92,
                    )
                    _add_candidate(p_cid, p_doc, p_meta, min(p_dist, 0.16), edge, base_score=bonus)

        # Forward <Link href="/stocks/..."> -> target Next.js page -> child HTTP component
        for fe_cid, fe_doc, fe_meta in fe_chunks:
            fe_fp = normalize_repo_path(str(fe_meta.get("file_path") or ""))
            fe_sym = str(fe_meta.get("symbol_name") or "")
            for l_match in _NEXT_LINK_HREF_RE.finditer(fe_doc):
                raw_href = l_match.group(2) if l_match.group(2) is not None else (l_match.group(4) or "")
                norm_href = normalize_http_path_for_retrieval(raw_href)
                if not norm_href or norm_href == "/":
                    continue
                target_page = self._match_nextjs_page(norm_href, indexed_files)
                if not target_page or target_page.lower() in primary_files_norm:
                    continue
                page_chunk = self._pick_page_component_chunk(
                    repository_name, repository_id, target_page, file_cache
                )
                if page_chunk is not None:
                    pc_cid, pc_doc, pc_meta, pc_dist = page_chunk
                    edge = CrossStackEdge(
                        repository_id=repo_scope_id,
                        source_file=fe_fp,
                        source_line_range=_line_span(fe_meta),
                        source_symbol=fe_sym,
                        target_file=target_page,
                        target_line_range=_line_span(pc_meta),
                        target_symbol=str(pc_meta.get("symbol_name") or ""),
                        relationship_type="ui_link_to_page",
                        evidence=f"<Link href={raw_href!r}> -> {target_page}",
                        verification_status="verified",
                        confidence=0.90,
                    )
                    _add_candidate(pc_cid, pc_doc, pc_meta, min(pc_dist, 0.18), edge)

                    # Hop 2 from linked page: if page renders an HTTP-calling child component
                    if self.max_hops >= 2:
                        child_routes = self._follow_page_to_http_route(
                            repository_name,
                            repository_id,
                            page_file=target_page,
                            page_doc=pc_doc,
                            indexed_files=indexed_files,
                            ts_aliases=ts_aliases,
                            cache=file_cache,
                        )
                        for cr_cid, cr_doc, cr_meta, cr_dist, cr_edge in child_routes:
                            _add_candidate(cr_cid, cr_doc, cr_meta, cr_dist, cr_edge, base_score=1.0)

        # 1C / Hop 2: Backend Route Handler -> Service Implementation
        if self.max_hops >= 2 or hop1_route_chunks:
            hop1_cids = {c[0] for c in hop1_route_chunks}
            route_sources = list(hop1_route_chunks)
            for cid, doc, meta in zip(p_ids, p_docs, p_metas):
                if isinstance(meta, dict):
                    fp = normalize_repo_path(str(meta.get("file_path") or ""))
                    if ("/routers/" in f"/{fp.lower()}" or "/routes/" in f"/{fp.lower()}") and fp.endswith(".py"):
                        if str(cid) not in hop1_cids:
                            route_sources.append((str(cid), str(doc), dict(meta)))

            for r_cid, r_doc, r_meta in route_sources:
                r_fp = normalize_repo_path(str(r_meta.get("file_path") or ""))
                svc_targets = self._resolve_route_to_services(
                    repository_name,
                    repository_id,
                    route_file=r_fp,
                    route_doc=r_doc,
                    indexed_files=indexed_files,
                    cache=file_cache,
                )
                hop_bonus = 2.0 if r_cid in hop1_cids else 0.0
                for s_cid, s_doc, s_meta, s_dist, s_edge in svc_targets:
                    _add_candidate(s_cid, s_doc, s_meta, min(s_dist, 0.14), s_edge, base_score=hop_bonus)

        # 1D. Reverse Backend Service -> Caller Route (for debugging / service usage queries)
        if response_intent in {
            "debugging",
            "data_flow_trace",
            "change_impact",
            "code",
        }:
            retrieved_router_docs = [
                str(doc)
                for doc, m in zip(p_docs, p_metas)
                if isinstance(m, dict)
                and "/routers/" in f"/{normalize_repo_path(str(m.get('file_path') or '')).lower()}"
            ]
            svc_chunks = [
                (str(cid), str(doc), dict(meta))
                for cid, doc, meta in zip(p_ids, p_docs, p_metas)
                if isinstance(meta, dict)
                and "/services/" in f"/{normalize_repo_path(str(meta.get('file_path') or '')).lower()}"
                and normalize_repo_path(str(meta.get("file_path") or "")).endswith(".py")
                and not normalize_repo_path(str(meta.get("file_path") or "")).endswith("__init__.py")
            ]
            for s_cid, s_doc, s_meta in svc_chunks[:2]:
                s_fp = normalize_repo_path(str(s_meta.get("file_path") or ""))
                s_sym = str(s_meta.get("symbol_name") or "")
                svc_cls = s_sym.split(".")[0] if s_sym else ""
                svc_meth = s_sym.split(".")[-1] if "." in s_sym else ""
                already_has_caller = any(
                    (svc_meth and re.search(rf"\b{re.escape(svc_meth)}\b", rd))
                    or (svc_cls and re.search(rf"\b{re.escape(svc_cls)}\b", rd))
                    for rd in retrieved_router_docs
                )
                if already_has_caller:
                    continue
                caller = self._find_caller_route_for_service(
                    repository_name,
                    repository_id,
                    service_file=s_fp,
                    service_symbol=s_sym,
                    indexed_files=indexed_files,
                    cache=file_cache,
                )
                if caller is not None:
                    c_cid, c_doc, c_meta, c_dist, c_evid = caller
                    edge = CrossStackEdge(
                        repository_id=repo_scope_id,
                        source_file=s_fp,
                        source_line_range=_line_span(s_meta),
                        source_symbol=s_sym,
                        target_file=normalize_repo_path(str(c_meta.get("file_path") or "")),
                        target_line_range=_line_span(c_meta),
                        target_symbol=str(c_meta.get("symbol_name") or ""),
                        relationship_type="be_service_to_caller_route",
                        evidence=c_evid,
                        verification_status="verified",
                        confidence=0.90,
                    )
                    _add_candidate(c_cid, c_doc, c_meta, min(c_dist, 0.18), edge, base_score=1.5)

        # Deterministic budget allocation: prefer high-relevance, coherent execution
        # paths and avoid redundant same-(source_file, rel_type) saturation when
        # diverse hop candidates are available.
        ranked_pending = sorted(
            pending_by_cid.values(),
            key=lambda item: (-item[5], item[3], item[4].target_file, item[4].target_symbol),
        )
        selected_chunks: list[tuple[str, str, dict[str, Any], float]] = []
        selected_cids: set[str] = set()
        seen_hop_buckets: set[tuple[str, str]] = set()
        deferred: list[tuple[str, str, dict[str, Any], float, CrossStackEdge, float]] = []

        for item in ranked_pending:
            cid, doc, meta, dist, edge, score = item
            if len(selected_chunks) >= self.max_extra_chunks:
                excluded_edges.append((edge, "budget_limit"))
                continue
            hop_bucket = (edge.source_file.lower(), edge.relationship_type)
            if hop_bucket in seen_hop_buckets and len(ranked_pending) > self.max_extra_chunks:
                deferred.append(item)
                continue
            seen_hop_buckets.add(hop_bucket)
            selected_cids.add(cid)
            selected_chunks.append((cid, doc, meta, dist))

        for item in deferred:
            cid, doc, meta, dist, edge, score = item
            if cid in selected_cids:
                continue
            if len(selected_chunks) >= self.max_extra_chunks:
                excluded_edges.append((edge, "redundant_same_hop"))
                continue
            selected_cids.add(cid)
            selected_chunks.append((cid, doc, meta, dist))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        payload = {
            "ids": [[c[0] for c in selected_chunks]],
            "documents": [[c[1] for c in selected_chunks]],
            "metadatas": [[c[2] for c in selected_chunks]],
            "distances": [[c[3] for c in selected_chunks]],
        }
        verified_count = sum(1 for e in edges if e.verification_status == "verified")
        probable_count = sum(1 for e in edges if e.verification_status == "probable")
        return CrossStackExpansionResult(
            payload=payload,
            edges=tuple(edges),
            excluded_edges=tuple(excluded_edges),
            verified_count=verified_count,
            probable_count=probable_count,
            rejected_count=rejected_count,
            added_count=len(selected_chunks),
            elapsed_ms=round(elapsed_ms, 2),
        )

    def _get_indexed_files(
        self, repository_name: str, repository_id: str | None
    ) -> list[str]:
        if hasattr(self.search_service, "list_indexed_files"):
            try:
                kwargs = {"repository_id": repository_id} if repository_id is not None else {}
                files = self.search_service.list_indexed_files(repository_name, **kwargs)
                return [normalize_repo_path(f) for f in files if f]
            except Exception:
                return []
        return []

    def _get_file_chunks(
        self,
        repository_name: str,
        repository_id: str | None,
        file_path: str,
        cache: dict[str, list[tuple[str, str, dict[str, Any], float]]],
    ) -> list[tuple[str, str, dict[str, Any], float]]:
        norm = normalize_repo_path(file_path)
        if norm in cache:
            return cache[norm]
        kwargs = {"repository_id": repository_id} if repository_id is not None else {}
        try:
            res = self.search_service.retrieve_by_files_payload(
                repository_name, [norm], max_results=24, **kwargs
            )
        except Exception:
            cache[norm] = []
            return []

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        out: list[tuple[str, str, dict[str, Any], float]] = []
        for i, (cid, doc, meta) in enumerate(zip(ids, docs, metas)):
            if not isinstance(meta, dict):
                continue
            chunk_repo = str(meta.get("repository_id") or "").strip()
            if repository_id and chunk_repo and chunk_repo != repository_id:
                continue
            out.append(
                (
                    str(cid),
                    str(doc or ""),
                    dict(meta),
                    float(dists[i]) if i < len(dists) and dists[i] is not None else 0.2,
                )
            )
        cache[norm] = out
        return out

    def _load_ts_aliases(
        self,
        repository_name: str,
        repository_id: str | None,
        indexed_files: Sequence[str],
        cache: dict[str, list[tuple[str, str, dict[str, Any], float]]],
    ) -> dict[str, str]:
        aliases: dict[str, str] = {}
        tsconfig = next(
            (f for f in indexed_files if f.lower() in {"tsconfig.json", "jsconfig.json"}),
            None,
        )
        if tsconfig:
            chunks = self._get_file_chunks(repository_name, repository_id, tsconfig, cache)
            raw_text = "\n".join(c[1] for c in chunks)
            try:
                parsed = json.loads(raw_text)
                paths = (parsed.get("compilerOptions") or {}).get("paths") or {}
                for k, v in paths.items():
                    if isinstance(v, list) and v:
                        prefix_k = k.rstrip("*")
                        prefix_v = str(v[0]).lstrip("./").rstrip("*")
                        aliases[prefix_k] = prefix_v
            except Exception:
                pass
        if "@/" not in aliases and any(f.startswith("src/") for f in indexed_files):
            aliases["@/"] = "src/"
        return aliases

    def _build_backend_routes_index(
        self,
        repository_name: str,
        repository_id: str | None,
        indexed_files: Sequence[str],
        cache: dict[str, list[tuple[str, str, dict[str, Any], float]]],
    ) -> list[dict[str, str]]:
        py_files = [f for f in indexed_files if f.lower().endswith(".py")]
        entry_files = [
            f
            for f in py_files
            if f.lower().endswith(("main.py", "app.py", "urls.py", "api.py"))
        ]
        router_prefixes: dict[str, str] = {}
        for ef in entry_files:
            chunks = self._get_file_chunks(repository_name, repository_id, ef, cache)
            full_text = "\n".join(c[1] for c in chunks)
            for m in _INCLUDE_ROUTER_RE.finditer(full_text):
                router_expr = m.group(1)
                prefix = m.group(2) or ""
                stem = router_expr.split(".")[0].lower()
                router_prefixes[stem] = prefix.rstrip("/")

        router_files = [
            f
            for f in py_files
            if any(
                seg in f"/{f.lower()}"
                for seg in ("/routers/", "/routes/", "/api/", "/endpoints/")
            )
            or f.lower().endswith(("main.py", "app.py"))
        ]
        routes: list[dict[str, str]] = []
        for rf in router_files:
            chunks = self._get_file_chunks(repository_name, repository_id, rf, cache)
            # Sort chunks by start_line so multi-chunk files keep decorator+def contiguous
            chunks_sorted = sorted(
                chunks,
                key=lambda c: int(c[2].get("start_line") or 0),
            )
            combined = "\n".join(c[1] for c in chunks_sorted)
            stem = posixpath.basename(rf).rsplit(".", 1)[0].lower()
            prefix = router_prefixes.get(stem, "")
            for m in _PY_ROUTE_DECORATOR_RE.finditer(combined):
                method = m.group(1).upper()
                sub_path = m.group(2)
                handler_name = m.group(3)
                full_path = normalize_http_path_for_retrieval(f"{prefix}{sub_path}") or sub_path
                routes.append(
                    {
                        "method": method,
                        "full_path": full_path,
                        "handler_name": handler_name,
                        "file_path": rf,
                    }
                )
        return routes

    def _pick_handler_chunk(
        self,
        repository_name: str,
        repository_id: str | None,
        file_path: str,
        handler_name: str,
        cache: dict[str, list[tuple[str, str, dict[str, Any], float]]],
    ) -> tuple[str, str, dict[str, Any], float] | None:
        chunks = self._get_file_chunks(repository_name, repository_id, file_path, cache)
        target_low = handler_name.lower()
        for c in chunks:
            sym = str(c[2].get("symbol_name") or "").lower()
            if sym == target_low or sym.endswith(f".{target_low}"):
                return c
        for c in chunks:
            if re.search(rf"\bdef\s+{re.escape(handler_name)}\b", c[1]):
                return c
        return None

    def _resolve_route_to_services(
        self,
        repository_name: str,
        repository_id: str | None,
        *,
        route_file: str,
        route_doc: str,
        indexed_files: Sequence[str],
        cache: dict[str, list[tuple[str, str, dict[str, Any], float]]],
    ) -> list[tuple[str, str, dict[str, Any], float, CrossStackEdge]]:
        route_chunks = self._get_file_chunks(repository_name, repository_id, route_file, cache)
        route_full = "\n".join(c[1] for c in route_chunks)
        imported_symbols: dict[str, str] = {}
        for m in _PY_IMPORT_FROM_RE.finditer(route_full):
            mod_path = m.group(1)
            syms = [s.strip().split(" as ")[0].strip() for s in m.group(2).strip("() ").split(",")]
            for s in syms:
                if s:
                    imported_symbols[s] = mod_path

        # Find instantiated classes (e.g. PredictionService()) or Depends(get_X_service)
        candidate_calls: list[tuple[str, str | None, str]] = []
        for cls_name, mod_path in imported_symbols.items():
            if not mod_path.startswith("app.services") and ".services." not in mod_path:
                continue
            if re.search(rf"\b{re.escape(cls_name)}\s*\(", route_doc):
                # Check method call like `service.predict_next_day`
                m_call = re.search(
                    r"\b[A-Za-z_][\w]*\.([A-Za-z_][\w]*)\b",
                    route_doc,
                )
                # Prefer explicit `service.<method>` or `to_thread(<var>.<method>`
                called_method = None
                for cm in re.finditer(
                    r"\b([A-Za-z_][\w]*)\.([A-Za-z_][\w]*)\b", route_doc
                ):
                    obj, meth = cm.group(1), cm.group(2)
                    if obj not in {"asyncio", "logger", "router", "HTTPException"} and not meth.startswith("_"):
                        called_method = meth
                        break
                candidate_calls.append((mod_path, called_method, f"{cls_name}().{called_method or ''}"))

        for dm in _DEPENDS_RE.finditer(route_doc):
            param_name, type_name, dep_fn = dm.group(1), dm.group(2), dm.group(3)
            mod_path = imported_symbols.get(type_name)
            if mod_path and (".services." in mod_path or mod_path.startswith("app.services")):
                m_call = re.search(
                    rf"\b{re.escape(param_name)}\.([A-Za-z_][\w]*)\b", route_doc
                )
                called_method = m_call.group(1) if m_call else None
                candidate_calls.append(
                    (mod_path, called_method, f"Depends({dep_fn}) -> {type_name}.{called_method or ''}")
                )

        results: list[tuple[str, str, dict[str, Any], float, CrossStackEdge]] = []
        for mod_path, called_method, evidence_str in candidate_calls:
            target_file = self._resolve_python_module_to_file(mod_path, indexed_files)
            if not target_file:
                continue
            svc_chunks = self._get_file_chunks(repository_name, repository_id, target_file, cache)
            picked = None
            if called_method:
                for c in svc_chunks:
                    sym = str(c[2].get("symbol_name") or "").lower()
                    if sym == called_method.lower() or sym.endswith(f".{called_method.lower()}"):
                        picked = c
                        break
            if picked is None:
                for c in svc_chunks:
                    if str(c[2].get("chunk_type") or "").lower() in {"method", "function", "class"}:
                        picked = c
                        break
            if picked is not None:
                s_cid, s_doc, s_meta, s_dist = picked
                edge = CrossStackEdge(
                    repository_id=repository_id or repository_name,
                    source_file=route_file,
                    source_line_range=None,
                    source_symbol="",
                    target_file=target_file,
                    target_line_range=_line_span(s_meta),
                    target_symbol=str(s_meta.get("symbol_name") or ""),
                    relationship_type="be_route_to_be_service",
                    evidence=evidence_str,
                    verification_status="verified",
                    confidence=0.94,
                )
                results.append((s_cid, s_doc, s_meta, s_dist, edge))
        return results

    @staticmethod
    def _resolve_python_module_to_file(
        mod_path: str, indexed_files: Sequence[str]
    ) -> str | None:
        rel = mod_path.replace(".", "/") + ".py"
        for f in indexed_files:
            f_norm = normalize_repo_path(f)
            if f_norm == rel or f_norm.endswith("/" + rel):
                return f_norm
        return None

    def _resolve_ts_import(
        self,
        from_file: str,
        specifier: str,
        ts_aliases: dict[str, str],
        indexed_files: Sequence[str],
    ) -> str | None:
        base = None
        for alias_prefix, target_prefix in ts_aliases.items():
            if specifier.startswith(alias_prefix):
                base = target_prefix + specifier[len(alias_prefix) :]
                break
        if base is None and specifier.startswith("."):
            base = posixpath.normpath(posixpath.join(posixpath.dirname(from_file), specifier))
        if not base:
            return None

        candidates = [base]
        for ext in (".tsx", ".ts", ".jsx", ".js", "/index.tsx", "/index.ts"):
            candidates.append(base + ext)
        indexed_map = {f.lower(): f for f in indexed_files}
        for c in candidates:
            if c.lower() in indexed_map:
                return indexed_map[c.lower()]
        return None

    def _find_parent_pages_for_component(
        self,
        repository_name: str,
        repository_id: str | None,
        *,
        component_file: str,
        component_symbol: str,
        indexed_files: Sequence[str],
        ts_aliases: dict[str, str],
        cache: dict[str, list[tuple[str, str, dict[str, Any], float]]],
    ) -> list[tuple[str, str, dict[str, Any], float]]:
        page_files = [
            f
            for f in indexed_files
            if f.lower().endswith(("page.tsx", "page.jsx"))
        ]
        # Prefer dynamic detail pages (e.g. [symbol]/page.tsx) over landing pages
        page_files.sort(key=lambda f: (0 if "[" in f else 1, len(f)))
        matches: list[tuple[str, str, dict[str, Any], float]] = []
        for pf in page_files:
            chunks = self._get_file_chunks(repository_name, repository_id, pf, cache)
            full_text = "\n".join(c[1] for c in chunks)
            imported = False
            for m in _TS_IMPORT_RE.finditer(full_text):
                names = m.group(1) or m.group(2) or ""
                spec = m.group(3)
                if component_symbol not in names:
                    continue
                resolved = self._resolve_ts_import(pf, spec, ts_aliases, indexed_files)
                if resolved and resolved.lower() == component_file.lower():
                    imported = True
                    break
            if imported and re.search(rf"<{re.escape(component_symbol)}\b", full_text):
                picked = self._pick_page_component_chunk(
                    repository_name, repository_id, pf, cache, required_jsx=component_symbol
                )
                if picked is not None:
                    matches.append(picked)
        return matches

    def _pick_page_component_chunk(
        self,
        repository_name: str,
        repository_id: str | None,
        page_file: str,
        cache: dict[str, list[tuple[str, str, dict[str, Any], float]]],
        required_jsx: str | None = None,
    ) -> tuple[str, str, dict[str, Any], float] | None:
        chunks = self._get_file_chunks(repository_name, repository_id, page_file, cache)
        if required_jsx:
            for c in chunks:
                if re.search(rf"<{re.escape(required_jsx)}\b", c[1]):
                    return c
        for c in chunks:
            sym = str(c[2].get("symbol_name") or "").lower()
            ctype = str(c[2].get("chunk_type") or "").lower()
            if ctype in {"function", "component"} and sym not in {
                "generatemetadata",
                "generatestaticparams",
                "imports",
            }:
                return c
        return chunks[0] if chunks else None

    @staticmethod
    def _match_nextjs_page(norm_href: str, indexed_files: Sequence[str]) -> str | None:
        href_segs = [s for s in norm_href.split("/") if s]
        if not href_segs:
            return None
        for f in indexed_files:
            f_low = f.lower()
            if not f_low.endswith(("page.tsx", "page.jsx")):
                continue
            # Extract route segments under src/app/ or app/
            parts = f.split("/")
            if "app" not in parts:
                continue
            app_idx = parts.index("app")
            route_parts = [
                p
                for p in parts[app_idx + 1 : -1]
                if not (p.startswith("(") and p.endswith(")"))
            ]
            if len(route_parts) != len(href_segs):
                continue
            ok = True
            for rp, hs in zip(route_parts, href_segs):
                if rp.startswith("[") and rp.endswith("]"):
                    continue
                if hs == "{param}":
                    continue
                if rp.lower() != hs.lower():
                    ok = False
                    break
            if ok:
                return f
        return None

    def _follow_page_to_http_route(
        self,
        repository_name: str,
        repository_id: str | None,
        *,
        page_file: str,
        page_doc: str,
        indexed_files: Sequence[str],
        ts_aliases: dict[str, str],
        cache: dict[str, list[tuple[str, str, dict[str, Any], float]]],
    ) -> list[tuple[str, str, dict[str, Any], float, CrossStackEdge]]:
        page_chunks = self._get_file_chunks(repository_name, repository_id, page_file, cache)
        full_text = "\n".join(c[1] for c in page_chunks)
        routes_index = self._build_backend_routes_index(
            repository_name, repository_id, indexed_files, cache
        )
        out: list[tuple[str, str, dict[str, Any], float, CrossStackEdge]] = []
        for m in _TS_IMPORT_RE.finditer(full_text):
            spec = m.group(3)
            resolved = self._resolve_ts_import(page_file, spec, ts_aliases, indexed_files)
            if not resolved:
                continue
            comp_chunks = self._get_file_chunks(repository_name, repository_id, resolved, cache)
            for c_cid, c_doc, c_meta, c_dist in comp_chunks:
                for method, norm_path in extract_http_calls_from_chunk(c_doc):
                    matched = [
                        rt
                        for rt in routes_index
                        if rt["method"] == method
                        and route_paths_match_for_retrieval(norm_path, rt["full_path"])
                    ]
                    if len(matched) == 1:
                        rt = matched[0]
                        rt_chunk = self._pick_handler_chunk(
                            repository_name,
                            repository_id,
                            rt["file_path"],
                            rt["handler_name"],
                            cache,
                        )
                        if rt_chunk is not None:
                            r_cid, r_doc, r_meta, r_dist = rt_chunk
                            edge = CrossStackEdge(
                                repository_id=repository_id or repository_name,
                                source_file=resolved,
                                source_line_range=_line_span(c_meta),
                                source_symbol=str(c_meta.get("symbol_name") or ""),
                                target_file=rt["file_path"],
                                target_line_range=_line_span(r_meta),
                                target_symbol=rt["handler_name"],
                                relationship_type="fe_http_to_be_route",
                                evidence=f"{method} {norm_path} -> {rt['full_path']}",
                                verification_status="verified",
                                confidence=0.95,
                            )
                            out.append((r_cid, r_doc, r_meta, min(r_dist, 0.16), edge))
                            return out
        return out

    def _find_caller_route_for_service(
        self,
        repository_name: str,
        repository_id: str | None,
        *,
        service_file: str,
        service_symbol: str,
        indexed_files: Sequence[str],
        cache: dict[str, list[tuple[str, str, dict[str, Any], float]]],
    ) -> tuple[str, str, dict[str, Any], float, str] | None:
        svc_mod_suffix = service_file.replace("/", ".").removesuffix(".py")
        if svc_mod_suffix.startswith("backend."):
            svc_mod_suffix = svc_mod_suffix[len("backend.") :]
        svc_stem = posixpath.basename(service_file).rsplit(".", 1)[0]
        svc_cls = service_symbol.split(".")[0] if service_symbol else ""
        svc_meth = service_symbol.split(".")[-1] if "." in service_symbol else ""

        router_files = [
            f
            for f in indexed_files
            if f.lower().endswith(".py")
            and ("/routers/" in f"/{f.lower()}" or "/routes/" in f"/{f.lower()}")
        ]
        for rf in router_files:
            chunks = self._get_file_chunks(repository_name, repository_id, rf, cache)
            full_text = "\n".join(c[1] for c in chunks)
            if svc_mod_suffix not in full_text and svc_stem not in full_text:
                continue
            for c in chunks:
                ctype = str(c[2].get("chunk_type") or "").lower()
                if ctype == "imports":
                    continue
                doc = c[1]
                if (svc_meth and re.search(rf"\b{re.escape(svc_meth)}\b", doc)) or (
                    svc_cls and re.search(rf"\b{re.escape(svc_cls)}\b", doc)
                ):
                    return (
                        c[0],
                        c[1],
                        c[2],
                        c[3],
                        f"Router {rf} calls {service_symbol or svc_stem}",
                    )
        return None
