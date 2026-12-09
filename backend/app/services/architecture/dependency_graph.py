from __future__ import annotations

import ast
import collections
import functools
import keyword
import logging
import posixpath
import re
import textwrap
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from enum import StrEnum

from app.models.architecture import (
    ArchitectureEdgeRecord,
    ArchitectureEvidenceRecord,
    ArchitectureNodeRecord,
)
from app.services.architecture.js_ts_extractor import JsTsImportExtractor

logger = logging.getLogger(__name__)


class MappingStatus(StrEnum):
    VERIFIED = "VERIFIED"
    SLOT_COUNT_MISMATCH = "SLOT_COUNT_MISMATCH"
    SLOT_ATTRIBUTE_MISMATCH = "SLOT_ATTRIBUTE_MISMATCH"
    NORMALIZATION_SYNTAX_ERROR = "NORMALIZATION_SYNTAX_ERROR"
    GROUP_EVIDENCE_CONFLICT = "GROUP_EVIDENCE_CONFLICT"
    NON_CONTIGUOUS_INDEX_SEQUENCE = "NON_CONTIGUOUS_INDEX_SEQUENCE"
    CONFLICTING_PROVENANCE = "CONFLICTING_PROVENANCE"
    JS_TS_SEQUENCE_MISMATCH = "JS_TS_SEQUENCE_MISMATCH"
    SYNTACTIC_FALLBACK = "SYNTACTIC_FALLBACK"


class EvidenceResolutionStatus(StrEnum):
    RESOLVED = "RESOLVED"
    EXACT_DUPLICATE_COLLAPSED = "EXACT_DUPLICATE_COLLAPSED"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"


@dataclass(frozen=True)
class ExpectedSlot:
    declaration_index: int  # 0-indexed within snippet/statement block
    target_raw: str  # Module name (e.g. 'utils', 'os')
    symbol_name: str | None  # Symbol name or None
    dependency_type: str  # 'import', 'import_from', 'require', etc.


@dataclass(frozen=True)
class EvidenceSpan:
    start_line: int
    end_line: int
    evidence_id: str


@dataclass(frozen=True)
class AggregatedFileEdge:
    source_file: str
    target: str
    target_type: str  # 'internal' or 'external'
    statement_count: int
    imported_symbol_count: int
    distinct_symbol_count: int
    symbols: tuple[str, ...]
    dependency_types: tuple[str, ...]
    is_type_only: bool
    resolution_status: str
    weight: int
    evidence_spans: tuple[EvidenceSpan, ...]
    declaration_uids: tuple[str, ...]


@dataclass(frozen=True)
class DependencyNodeMetric:
    file_path: str
    layer: str
    in_degree: int
    out_degree: int
    external_out_degree: int
    is_leaf: bool
    is_root: bool


@dataclass(frozen=True)
class StronglyConnectedComponent:
    component_id: int
    size: int
    member_files: tuple[str, ...]
    internal_edge_count: int


@dataclass(frozen=True)
class UnresolvedDiagnosticItem:
    source_file: str
    target_raw: str
    import_statement: str
    start_line: int
    end_line: int
    resolution_status: str
    notes: str | None = None


@dataclass(frozen=True)
class QuarantinedEdgeItem:
    edge_id: str
    source_file: str
    line_span: str
    reason: str
    detail: str


# ---------------------------------------------------------------------------
# Path Validation & Canonicalization (Strict 7-Step Sequence)
# ---------------------------------------------------------------------------


def validate_and_canonicalize_path(raw_path: str, active_file_nodes: set[str]) -> str:
    """
    Validates and canonicalizes a repository-relative POSIX file path.
    Rejects malformed inputs, path traversals, drive prefixes, and unknown files.
    Never silently modifies legitimate filenames with spaces.
    """
    if not raw_path or not raw_path.strip():
        raise ValueError("Invalid file path: path cannot be empty or whitespace-only.")

    # 1. Reject null bytes
    if "\x00" in raw_path:
        raise ValueError("Invalid file path: path cannot contain null bytes.")

    # 2. Reject POSIX absolute paths
    if raw_path.startswith("/"):
        raise ValueError("Invalid file path: absolute POSIX paths are prohibited.")

    # 3. Reject Windows absolute and drive-prefixed paths
    if re.match(r"^[a-zA-Z]:", raw_path) or raw_path.startswith("\\") or raw_path.startswith("//"):
        raise ValueError("Invalid file path: Windows drive-prefixed or UNC paths are prohibited.")

    # 4. Check for repeated separators before normalization
    if "//" in raw_path or "\\\\" in raw_path:
        raise ValueError("Invalid file path: repeated consecutive separators are prohibited.")

    # 5. Inspect individual segments for traversal and empty segments
    clean_separators = raw_path.replace("\\", "/")
    segments = clean_separators.split("/")
    for segment in segments:
        if segment in {"..", "."}:
            raise ValueError("Invalid file path: path traversal sequences are prohibited.")
        if not segment:
            raise ValueError("Invalid file path: empty path segment detected.")

    # 6. Canonicalize relative POSIX path
    canonical = posixpath.normpath(clean_separators)
    if canonical.startswith("../") or canonical == ".":
        raise ValueError("Invalid file path: path traversal sequences are prohibited.")

    # 7. Verify membership in active graph file nodes
    if canonical not in active_file_nodes:
        raise FileNotFoundError(f"File '{canonical}' not found in active architecture graph.")

    return canonical


# ---------------------------------------------------------------------------
# Evidence Deduplication & Snippet Normalization
# ---------------------------------------------------------------------------


def deduplicate_edge_evidence(
    evidence_rows: list[ArchitectureEvidenceRecord],
) -> tuple[ArchitectureEvidenceRecord | None, EvidenceResolutionStatus]:
    """
    Deduplicates evidence rows for a single edge.
    Collapses exact duplicates; flags and quarantines conflicting evidence.
    Never picks an arbitrary first row when evidence conflicts.
    """
    if not evidence_rows:
        return None, EvidenceResolutionStatus.RESOLVED

    if len(evidence_rows) == 1:
        return evidence_rows[0], EvidenceResolutionStatus.RESOLVED

    first = evidence_rows[0]
    is_exact_dup = True
    for ev in evidence_rows[1:]:
        if (
            ev.start_line != first.start_line
            or ev.end_line != first.end_line
            or ev.raw_snippet.strip() != first.raw_snippet.strip()
            or ev.evidence_type != first.evidence_type
        ):
            is_exact_dup = False
            break

    if is_exact_dup:
        return first, EvidenceResolutionStatus.EXACT_DUPLICATE_COLLAPSED

    return None, EvidenceResolutionStatus.CONFLICTING_EVIDENCE


_SIMPLE_FROM_IMPORT_RE = re.compile(
    r"\Afrom[ \t]+([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)"
    r"[ \t]+import[ \t]+([A-Za-z_][A-Za-z0-9_]*)\Z"
)


def _fast_parse_simple_python_from_import(canonical_snippet: str) -> list[ExpectedSlot] | None:
    """
    Narrow fast-path for simple single-line `from pkg.mod import Symbol` statements.
    Rejects aliases, commas, parentheses, relative imports, comments, semicolons,
    multiline snippets, Python keywords, and `__future__` imports, delegating all
    other snippets to `safe_normalize_python_snippet()`.
    """
    m = _SIMPLE_FROM_IMPORT_RE.match(canonical_snippet)
    if m is None:
        return None
    mod, sym = m.group(1), m.group(2)
    if mod == "__future__" or keyword.iskeyword(sym):
        return None
    if any(keyword.iskeyword(part) for part in mod.split(".")):
        return None
    return [
        ExpectedSlot(
            declaration_index=0,
            target_raw=mod,
            symbol_name=sym,
            dependency_type="import_from",
        )
    ]


@functools.lru_cache(maxsize=2048)
def safe_normalize_python_snippet(raw_snippet: str) -> list[ast.stmt] | None:
    """
    Safely normalizes Python import snippets without altering syntactic tokens.
    Returns parsed AST import statements, or None if genuinely invalid/ambiguous.
    """
    if not raw_snippet or not raw_snippet.strip():
        return None

    clean = raw_snippet.replace("\r\n", "\n").strip()

    # Pass 1: Direct parse
    try:
        tree = ast.parse(clean)
        stmts = [stmt for stmt in tree.body if isinstance(stmt, (ast.Import, ast.ImportFrom))]
        if stmts:
            return stmts
    except SyntaxError:
        pass

    # Pass 2: Uniform dedent
    dedented = textwrap.dedent(clean)
    try:
        tree = ast.parse(dedented)
        stmts = [stmt for stmt in tree.body if isinstance(stmt, (ast.Import, ast.ImportFrom))]
        if stmts:
            return stmts
    except SyntaxError:
        pass

    # Pass 3: Multiline un-indent recovery (line 1 stripped by Stage 4.2 while lines 2+ indented)
    lines = clean.split("\n")
    if len(lines) > 1 and not lines[0].startswith(" ") and lines[1].startswith(" "):
        indent_len = len(lines[1]) - len(lines[1].lstrip(" "))
        realigned = (" " * indent_len) + lines[0] + "\n" + "\n".join(lines[1:])
        try:
            tree = ast.parse(textwrap.dedent(realigned))
            stmts = [stmt for stmt in tree.body if isinstance(stmt, (ast.Import, ast.ImportFrom))]
            if stmts:
                return stmts
        except SyntaxError:
            pass

    return None


@functools.lru_cache(maxsize=2048)
def parse_js_ts_snippet(raw_snippet: str, file_path: str = "") -> list[ExpectedSlot]:
    """
    Parses a JavaScript/TypeScript import snippet using Stage 4.2's JsTsImportExtractor
    and emits ordered ExpectedSlot objects.
    """
    if not raw_snippet or not raw_snippet.strip():
        return []

    extractor = JsTsImportExtractor()
    result = extractor.extract(raw_snippet, file_path)

    slots: list[ExpectedSlot] = []
    # In JsTsImportExtractor, declarations are scanned sequentially
    # We assign declaration_index based on distinct statement line spans or statement changes
    decl_counter = 0
    last_stmt_key = None

    for imp in result.imports:
        stmt_key = (imp.start_line, imp.end_line, imp.raw_statement.strip())
        if last_stmt_key is not None and stmt_key != last_stmt_key:
            decl_counter += 1
        last_stmt_key = stmt_key

        slots.append(
            ExpectedSlot(
                declaration_index=decl_counter,
                target_raw=imp.module_name or "",
                symbol_name=imp.symbol_name,
                dependency_type=imp.import_kind,
            )
        )

    return slots


# ---------------------------------------------------------------------------
# Iterative Tarjan SCC & Graph Algorithms
# ---------------------------------------------------------------------------


class IterativeTarjanSCC:
    """
    Computes Strongly Connected Components iteratively in O((V + E) log V) time
    (including deterministic neighbor sorting) and O(V + E) auxiliary space.
    Uses an explicit call stack to eliminate Python recursion limits.
    """

    def __init__(self, adjacency: dict[str, set[str]], all_nodes: list[str]):
        self.adj = adjacency
        self.sorted_adj: dict[str, list[str]] = {k: sorted(v) for k, v in adjacency.items()}
        self.nodes = sorted(all_nodes)  # Deterministic iteration order

    def compute(self) -> tuple[list[list[str]], list[str]]:
        dfn: dict[str, int] = {}
        lowlink: dict[str, int] = {}
        on_stack: set[str] = set()
        scc_stack: list[str] = []
        sccs: list[list[str]] = []
        self_loops: list[str] = []
        index = 0

        # 1. Identify self-loops deterministically
        for node in self.nodes:
            if node in self.adj.get(node, set()):
                self_loops.append(node)

        # 2. Iterate through all nodes to handle disconnected components
        for root in self.nodes:
            if root in dfn:
                continue

            call_stack: list[list] = []

            # Push root frame
            dfn[root] = lowlink[root] = index
            index += 1
            scc_stack.append(root)
            on_stack.add(root)
            neighbors = self.sorted_adj.get(root, [])
            call_stack.append([root, neighbors, 0])

            while call_stack:
                frame = call_stack[-1]
                u, u_neighbors, n_idx = frame[0], frame[1], frame[2]

                if n_idx < len(u_neighbors):
                    v = u_neighbors[n_idx]
                    frame[2] += 1

                    if v not in dfn:
                        dfn[v] = lowlink[v] = index
                        index += 1
                        scc_stack.append(v)
                        on_stack.add(v)
                        v_neighbors = self.sorted_adj.get(v, [])
                        call_stack.append([v, v_neighbors, 0])
                    elif v in on_stack:
                        lowlink[u] = min(lowlink[u], dfn[v])
                else:
                    call_stack.pop()

                    if call_stack:
                        parent_frame = call_stack[-1]
                        parent_node = parent_frame[0]
                        lowlink[parent_node] = min(lowlink[parent_node], lowlink[u])

                    if lowlink[u] == dfn[u]:
                        component: list[str] = []
                        while True:
                            w = scc_stack.pop()
                            on_stack.remove(w)
                            component.append(w)
                            if w == u:
                                break
                        sccs.append(component)

        non_trivial = [sorted(c) for c in sccs if len(c) > 1]
        non_trivial.sort(key=lambda c: (-len(c), c[0]))
        self_loops.sort()

        return non_trivial, self_loops


def find_shortest_path(
    adj: dict[str, set[str]],
    source: str,
    target: str,
) -> list[str]:
    """
    Finds the shortest directed dependency path using BFS with a predecessor map.
    Memory complexity: O(V). Time complexity: O((V + E) log V).
    """
    if source == target:
        return [source]

    queue = collections.deque([source])
    predecessor: dict[str, str] = {}
    visited: set[str] = {source}

    found = False
    while queue:
        current = queue.popleft()

        for neighbor in sorted(adj.get(current, set())):
            if neighbor not in visited:
                visited.add(neighbor)
                predecessor[neighbor] = current

                if neighbor == target:
                    found = True
                    break

                queue.append(neighbor)

        if found:
            break

    if not found:
        return []

    path: list[str] = []
    curr: str | None = target
    while curr is not None:
        path.append(curr)
        curr = predecessor.get(curr)

    path.reverse()
    return path


def traverse_dependencies(
    adj: dict[str, set[str]],
    start_file: str,
    max_depth: int = 2,
) -> dict[str, int]:
    """
    BFS traversal exploring downstream dependencies or upstream dependents.
    Returns map of reachable files to shortest hop distance. Cycle-safe.
    """
    visited: dict[str, int] = {start_file: 0}
    queue: collections.deque[tuple[str, int]] = collections.deque([(start_file, 0)])

    while queue:
        curr, depth = queue.popleft()
        if depth >= max_depth:
            continue

        for neighbor in sorted(adj.get(curr, set())):
            if neighbor not in visited:
                visited[neighbor] = depth + 1
                queue.append((neighbor, depth + 1))

    del visited[start_file]
    return visited


def extract_bounded_sample_cycles(
    adj: dict[str, set[str]],
    sccs: list[list[str]],
    max_cycles: int = 50,
    max_depth: int = 10,
    max_steps: int = 10000,
) -> list[list[str]]:
    """
    Bounded simple cycle search across non-trivial SCC subgraphs.
    Pruned by max_cycles, max_depth, and step budget. Deterministically canonicalized.
    """
    cycles: list[list[str]] = []
    seen_cycle_tuples: set[tuple[str, ...]] = set()
    steps = 0

    for scc in sccs:
        scc_set = set(scc)
        sub_adj: dict[str, list[str]] = {
            u: sorted([v for v in adj.get(u, set()) if v in scc_set]) for u in scc
        }

        for root in sorted(scc):
            if len(cycles) >= max_cycles or steps >= max_steps:
                break

            # Iterative DFS for simple cycles starting and ending at root
            # Stack elements: (current_node, neighbors, path, neighbor_index)
            stack: list[list] = [[root, sub_adj.get(root, []), [root], 0]]
            on_path: set[str] = {root}

            while stack:
                steps += 1
                if steps >= max_steps or len(cycles) >= max_cycles:
                    break

                frame = stack[-1]
                curr, neighbors, path, n_idx = frame[0], frame[1], frame[2], frame[3]

                if n_idx < len(neighbors) and len(path) <= max_depth:
                    nxt = neighbors[n_idx]
                    frame[3] += 1

                    if nxt == root and len(path) > 1:
                        # Found simple cycle starting at root
                        canonical = tuple(path)
                        if canonical not in seen_cycle_tuples:
                            seen_cycle_tuples.add(canonical)
                            cycles.append(list(path) + [root])
                    elif nxt not in on_path and nxt > root:
                        # nxt > root guarantees cycles are only found once per root
                        on_path.add(nxt)
                        stack.append([nxt, sub_adj.get(nxt, []), path + [nxt], 0])
                else:
                    on_path.remove(curr)
                    stack.pop()

    cycles.sort(key=lambda c: (len(c), c))
    return cycles[:max_cycles]


# ---------------------------------------------------------------------------
# Core DependencyGraph Engine
# ---------------------------------------------------------------------------


class DependencyGraph:
    """
    Immutable, high-performance in-memory dependency graph engine.
    Constructs file-level aggregated edges, performs declaration identity
    reconstruction, and executes Tarjan SCC and path queries.
    """

    def __init__(
        self,
        nodes: list[ArchitectureNodeRecord],
        edges: list[ArchitectureEdgeRecord],
        commit_hash: str = "unknown",
        graph_id: uuid.UUID | None = None,
    ):
        self.graph_id = graph_id or uuid.uuid4()
        self.commit_hash = commit_hash

        # Index nodes
        self.nodes_by_id: dict[str, ArchitectureNodeRecord] = {n.node_id: n for n in nodes}
        self.file_nodes: dict[str, ArchitectureNodeRecord] = {
            n.file_path: n for n in nodes if n.node_type == "file"
        }
        self.package_nodes: dict[str, ArchitectureNodeRecord] = {
            n.file_path: n for n in nodes if n.node_type == "package"
        }

        # Deduplicate and organize evidence
        self.quarantined_edges: list[QuarantinedEdgeItem] = []
        self.unresolved_items: list[UnresolvedDiagnosticItem] = []

        # Process edges and declarations
        self.aggregated_edges: list[AggregatedFileEdge] = []
        self.forward_adj: dict[str, set[str]] = {p: set() for p in self.file_nodes}
        self.reverse_adj: dict[str, set[str]] = {p: set() for p in self.file_nodes}
        self.external_deps_by_file: dict[str, set[str]] = {p: set() for p in self.file_nodes}

        self._build_graph(edges)

        # Precompute metrics and SCCs
        all_file_paths = sorted(self.file_nodes.keys())
        self.tarjan_detector = IterativeTarjanSCC(self.forward_adj, all_file_paths)
        self.sccs, self.self_loops = self.tarjan_detector.compute()

        # Build node metrics
        self.node_metrics: dict[str, DependencyNodeMetric] = {}
        for p in all_file_paths:
            node = self.file_nodes[p]
            in_deg = len(self.reverse_adj.get(p, set()))
            out_deg = len(self.forward_adj.get(p, set()))
            ext_deg = len(self.external_deps_by_file.get(p, set()))
            self.node_metrics[p] = DependencyNodeMetric(
                file_path=p,
                layer=node.layer,
                in_degree=in_deg,
                out_degree=out_deg,
                external_out_degree=ext_deg,
                is_leaf=(out_deg == 0),
                is_root=(in_deg == 0),
            )

    def _build_graph(self, raw_edges: list[ArchitectureEdgeRecord]) -> None:
        # Group raw edges by source_file
        edges_by_file: dict[str, list[ArchitectureEdgeRecord]] = collections.defaultdict(list)
        for e in raw_edges:
            edges_by_file[e.source_file].append(e)

        for source_file, file_edges in edges_by_file.items():
            self._process_file_edges(source_file, file_edges)

        # Sort aggregated edges deterministically
        self.aggregated_edges.sort(key=lambda e: (e.source_file, e.target))

    def _process_file_edges(
        self,
        source_file: str,
        edges: list[ArchitectureEdgeRecord],
    ) -> None:
        ext = posixpath.splitext(source_file)[1].lower()
        is_python = ext == ".py"
        is_js_ts = ext in {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts"}

        # 1. Deduplicate evidence per edge
        valid_edges: list[tuple[ArchitectureEdgeRecord, ArchitectureEvidenceRecord, int]] = []
        for edge in edges:
            # Extract file_idx from edge_id
            try:
                raw_idx = edge.edge_id.rsplit(":", 1)[-1]
                file_idx = int(raw_idx)
            except Exception:
                file_idx = -1

            deduped_ev, status = deduplicate_edge_evidence(edge.evidence)
            if status == EvidenceResolutionStatus.CONFLICTING_EVIDENCE or deduped_ev is None:
                self.quarantined_edges.append(
                    QuarantinedEdgeItem(
                        edge_id=edge.edge_id,
                        source_file=source_file,
                        line_span="unknown",
                        reason="CONFLICTING_PROVENANCE",
                        detail=f"Edge {edge.edge_id} has conflicting evidence records.",
                    )
                )
                continue

            valid_edges.append((edge, deduped_ev, file_idx))

        # 2. Group valid edges by line span: (start_line, end_line)
        groups: dict[
            tuple[int, int],
            list[tuple[ArchitectureEdgeRecord, ArchitectureEvidenceRecord, int]],
        ] = collections.defaultdict(list)
        for edge, ev, file_idx in valid_edges:
            groups[(ev.start_line, ev.end_line)].append((edge, ev, file_idx))

        # 3. Process each line-span group with consistency and slot-mapping checks
        # Aggregate buckets keyed by (source_file, target, target_type)
        buckets: dict[tuple[str, str, str], dict] = collections.defaultdict(
            lambda: {
                "declarations": set(),
                "symbol_occurrences": 0,
                "distinct_symbols": set(),
                "dependency_types": set(),
                "is_type_only_list": [],
                "resolution_status": "RESOLVED_INTERNAL",
                "evidence_spans": set(),
            }
        )

        for line_span, group_items in sorted(groups.items()):
            l_start, l_end = line_span
            line_span_str = f"{l_start}-{l_end}"

            # Group evidence consistency check
            canonical_snippet = group_items[0][1].raw_snippet.strip()
            group_conflict = False
            for edge, ev, _ in group_items[1:]:
                if ev.raw_snippet.strip() != canonical_snippet:
                    group_conflict = True
                    break

            if group_conflict:
                for edge, ev, _ in group_items:
                    self.quarantined_edges.append(
                        QuarantinedEdgeItem(
                            edge_id=edge.edge_id,
                            source_file=source_file,
                            line_span=line_span_str,
                            reason="GROUP_EVIDENCE_CONFLICT",
                            detail=f"Group {line_span_str} contains conflicting raw_snippets.",
                        )
                    )
                continue

            # Sort group items and check index contiguity only when multiple items exist
            if len(group_items) > 1:
                group_items.sort(key=lambda item: item[2])
                indices = [item[2] for item in group_items]
                has_gaps = False
                if all(idx >= 0 for idx in indices):
                    for i in range(len(indices) - 1):
                        if indices[i + 1] != indices[i] + 1:
                            has_gaps = True
                            break
                if has_gaps:
                    for edge, ev, _ in group_items:
                        self.quarantined_edges.append(
                            QuarantinedEdgeItem(
                                edge_id=edge.edge_id,
                                source_file=source_file,
                                line_span=line_span_str,
                                reason="NON_CONTIGUOUS_INDEX_SEQUENCE",
                                detail=f"Indices {indices} for line span {line_span_str} have gaps.",
                            )
                        )
                    continue

            # Parse snippet to expected slots
            expected_slots: list[ExpectedSlot] = []
            if is_python:
                fast_slots = _fast_parse_simple_python_from_import(canonical_snippet)
                if fast_slots is not None:
                    expected_slots = fast_slots
                else:
                    stmts = safe_normalize_python_snippet(canonical_snippet)
                    if stmts is not None:
                        d_idx = 0
                        for stmt in stmts:
                            if isinstance(stmt, ast.Import):
                                for alias in stmt.names:
                                    expected_slots.append(
                                        ExpectedSlot(
                                            declaration_index=d_idx,
                                            target_raw=alias.name,
                                            symbol_name=None,
                                            dependency_type="import",
                                        )
                                    )
                                d_idx += 1
                            elif isinstance(stmt, ast.ImportFrom):
                                for alias in stmt.names:
                                    expected_slots.append(
                                        ExpectedSlot(
                                            declaration_index=d_idx,
                                            target_raw=stmt.module or "",
                                            symbol_name=alias.name,
                                            dependency_type=(
                                                "future"
                                                if stmt.module == "__future__"
                                                else "import_from"
                                            ),
                                        )
                                    )
                                d_idx += 1
            elif is_js_ts:
                expected_slots = parse_js_ts_snippet(canonical_snippet, source_file)

            # Slot alignment validation
            declaration_map: dict[str, str] = {}  # edge_id -> declaration_uid

            if is_python or is_js_ts:
                if not expected_slots:
                    mapping_status = MappingStatus.NORMALIZATION_SYNTAX_ERROR
                elif len(expected_slots) != len(group_items):
                    mapping_status = MappingStatus.SLOT_COUNT_MISMATCH
                else:
                    slot_match = True
                    for i in range(len(group_items)):
                        edge, ev, _ = group_items[i]
                        slot = expected_slots[i]

                        # Validate slot attributes
                        edge_sym = edge.symbol_name or "*"
                        slot_sym = slot.symbol_name or "*"
                        if edge_sym != slot_sym:
                            slot_match = False
                            break

                        # Soft check: targets match or normalize similarly
                        if edge.target_raw != slot.target_raw and not (
                            slot.target_raw and edge.target_raw.endswith(slot.target_raw)
                        ):
                            slot_match = False
                            break

                    if not slot_match:
                        mapping_status = MappingStatus.SLOT_ATTRIBUTE_MISMATCH
                    else:
                        mapping_status = MappingStatus.VERIFIED

                if mapping_status != MappingStatus.VERIFIED:
                    for edge, ev, _ in group_items:
                        self.quarantined_edges.append(
                            QuarantinedEdgeItem(
                                edge_id=edge.edge_id,
                                source_file=source_file,
                                line_span=line_span_str,
                                reason=mapping_status.value,
                                detail=(
                                    f"Slot validation failed with {mapping_status.value} "
                                    f"for line span {line_span_str}."
                                ),
                            )
                        )
                    continue

                for i in range(len(group_items)):
                    edge, ev, _ = group_items[i]
                    slot = expected_slots[i]
                    decl_uid = f"{source_file}:{line_span_str}:{slot.declaration_index}"
                    declaration_map[edge.edge_id] = decl_uid
            else:
                for edge, ev, _ in group_items:
                    decl_uid = f"fallback:{edge.edge_id}"
                    declaration_map[edge.edge_id] = decl_uid

            # Populate aggregation buckets (cache ORM attributes in locals)
            for edge, ev, _ in group_items:
                edge_id = edge.edge_id
                decl_uid = declaration_map[edge_id]
                resolution = edge.resolution_status
                target_raw = edge.target_raw
                symbol_name = edge.symbol_name
                dep_type = edge.dependency_type
                is_type_only = edge.is_type_only
                ev_start = ev.start_line
                ev_end = ev.end_line

                if resolution == "RESOLVED_INTERNAL" and edge.resolved_target_file:
                    target_key = edge.resolved_target_file
                    target_type = "internal"
                    self.forward_adj[source_file].add(target_key)
                    self.reverse_adj[target_key].add(source_file)
                elif resolution == "RESOLVED_THIRD_PARTY":
                    target_key = target_raw or "external"
                    target_type = "external"
                    self.external_deps_by_file[source_file].add(target_key)
                else:
                    target_key = target_raw or "unresolved"
                    target_type = "external"
                    self.unresolved_items.append(
                        UnresolvedDiagnosticItem(
                            source_file=source_file,
                            target_raw=target_raw,
                            import_statement=ev.raw_snippet.strip(),
                            start_line=ev_start,
                            end_line=ev_end,
                            resolution_status=resolution,
                        )
                    )

                b = buckets[(source_file, target_key, target_type)]
                b["declarations"].add(decl_uid)
                b["symbol_occurrences"] += 1
                if symbol_name:
                    b["distinct_symbols"].add(symbol_name)
                b["dependency_types"].add(dep_type)
                b["is_type_only_list"].append(is_type_only)
                b["resolution_status"] = resolution
                b["evidence_spans"].add(
                    EvidenceSpan(
                        start_line=ev_start,
                        end_line=ev_end,
                        evidence_id=str(ev.id),
                    )
                )

        # Build AggregatedFileEdge objects
        for (src, tgt, ttype), data in buckets.items():
            decls = data["declarations"]
            syms = data["distinct_symbols"]
            dtypes = data["dependency_types"]
            spans = data["evidence_spans"]
            is_type_list = data["is_type_only_list"]
            statement_count = len(decls)
            agg_edge = AggregatedFileEdge(
                source_file=src,
                target=tgt,
                target_type=ttype,
                statement_count=statement_count,
                imported_symbol_count=data["symbol_occurrences"],
                distinct_symbol_count=len(syms),
                symbols=tuple(syms) if len(syms) <= 1 else tuple(sorted(syms)),
                dependency_types=tuple(dtypes) if len(dtypes) <= 1 else tuple(sorted(dtypes)),
                is_type_only=(all(is_type_list) if is_type_list else False),
                resolution_status=data["resolution_status"],
                weight=statement_count,
                evidence_spans=(
                    tuple(spans)
                    if len(spans) <= 1
                    else tuple(sorted(spans, key=lambda s: (s.start_line, s.end_line)))
                ),
                declaration_uids=tuple(decls) if len(decls) <= 1 else tuple(sorted(decls)),
            )
            self.aggregated_edges.append(agg_edge)

    # -----------------------------------------------------------------------
    # Public Query Methods
    # -----------------------------------------------------------------------

    def get_overview(
        self,
        layer: str | None = None,
        include_external: bool = False,
        limit_nodes: int = 500,
        limit_edges: int = 1000,
    ) -> tuple[
        list[DependencyNodeMetric], list[AggregatedFileEdge], bool, int, int, int, int, int, int
    ]:
        """
        Returns bounded overview nodes and edges with deterministic sorting and truncation metadata.
        """
        all_metrics = list(self.node_metrics.values())
        if layer:
            all_metrics = [m for m in all_metrics if m.layer == layer]

        # Sort nodes by total degree descending, then path ascending
        all_metrics.sort(key=lambda m: (-(m.in_degree + m.out_degree), m.file_path))
        total_matched_nodes = len(all_metrics)
        returned_nodes = all_metrics[:limit_nodes]
        nodes_truncated = total_matched_nodes > limit_nodes

        # Filter edges
        allowed_files = {m.file_path for m in returned_nodes}
        matched_edges = [
            e
            for e in self.aggregated_edges
            if e.source_file in allowed_files
            and (e.target_type == "internal" or include_external)
            and (e.target_type != "internal" or e.target in allowed_files)
        ]

        matched_edges.sort(key=lambda e: (-e.weight, e.source_file, e.target))
        total_matched_edges = len(matched_edges)
        returned_edges = matched_edges[:limit_edges]
        edges_truncated = total_matched_edges > limit_edges

        is_truncated = nodes_truncated or edges_truncated
        total_internal = sum(1 for e in self.aggregated_edges if e.target_type == "internal")
        total_external = sum(1 for e in self.aggregated_edges if e.target_type == "external")

        return (
            returned_nodes,
            returned_edges,
            is_truncated,
            total_matched_nodes,
            len(returned_nodes),
            total_matched_edges,
            len(returned_edges),
            total_internal,
            total_external,
        )

    def get_file_ego(
        self,
        focus_file: str,
        depth: int = 1,
        direction: str = "both",
        max_subgraph_nodes: int = 300,
    ) -> tuple[
        list[AggregatedFileEdge],
        list[AggregatedFileEdge],
        list[str],
        list[str],
        list[DependencyNodeMetric],
        list[AggregatedFileEdge],
        bool,
    ]:
        """
        Extracts bounded ego-network around a focus file.
        """
        downstream_map = (
            traverse_dependencies(self.forward_adj, focus_file, max_depth=depth)
            if direction in {"dependencies", "both"}
            else {}
        )
        upstream_map = (
            traverse_dependencies(self.reverse_adj, focus_file, max_depth=depth)
            if direction in {"dependents", "both"}
            else {}
        )

        transitive_deps = sorted(downstream_map.keys())
        transitive_dependents = sorted(upstream_map.keys())

        # Collect subgraph nodes
        subgraph_node_set = {focus_file} | set(transitive_deps) | set(transitive_dependents)
        total_sub_nodes = len(subgraph_node_set)
        is_truncated = total_sub_nodes > max_subgraph_nodes

        subgraph_nodes_sorted = sorted(
            [self.node_metrics[p] for p in subgraph_node_set if p in self.node_metrics],
            key=lambda m: (m.file_path != focus_file, m.file_path),
        )[:max_subgraph_nodes]
        truncated_node_set = {m.file_path for m in subgraph_nodes_sorted}

        direct_deps = [
            e
            for e in self.aggregated_edges
            if e.source_file == focus_file and e.target_type == "internal"
        ]
        direct_dependents = [
            e
            for e in self.aggregated_edges
            if e.target == focus_file and e.target_type == "internal"
        ]

        subgraph_edges = [
            e
            for e in self.aggregated_edges
            if e.source_file in truncated_node_set and e.target in truncated_node_set
        ]

        return (
            direct_deps,
            direct_dependents,
            transitive_deps,
            transitive_dependents,
            subgraph_nodes_sorted,
            subgraph_edges,
            is_truncated,
        )

    def find_path(
        self,
        source_file: str,
        target_file: str,
    ) -> tuple[bool, int, list[str], list[AggregatedFileEdge]]:
        """
        Finds the shortest directed path between source_file and target_file.
        """
        path = find_shortest_path(self.forward_adj, source_file, target_file)
        if not path:
            return False, 0, [], []

        path_edges: list[AggregatedFileEdge] = []
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            edge = next(
                (
                    e
                    for e in self.aggregated_edges
                    if e.source_file == u and e.target == v and e.target_type == "internal"
                ),
                None,
            )
            if edge:
                path_edges.append(edge)

        return True, len(path) - 1, path, path_edges

    def get_sccs_and_cycles(
        self,
        include_sample_cycles: bool = True,
        max_cycles: int = 50,
    ) -> tuple[list[StronglyConnectedComponent], list[str], list[list[str]], bool]:
        """
        Returns Strongly Connected Components, self-loops, and bounded sample cycles.
        """
        file_to_scc: dict[str, int] = {}
        for cid, scc in enumerate(self.sccs):
            for f in scc:
                file_to_scc[f] = cid

        scc_internal_edges: dict[int, int] = collections.defaultdict(int)
        for e in self.aggregated_edges:
            if e.target_type == "internal":
                cid1 = file_to_scc.get(e.source_file)
                if cid1 is not None and cid1 == file_to_scc.get(e.target):
                    scc_internal_edges[cid1] += 1

        scc_models: list[StronglyConnectedComponent] = []
        for cid, scc in enumerate(self.sccs):
            scc_models.append(
                StronglyConnectedComponent(
                    component_id=cid,
                    size=len(scc),
                    member_files=tuple(scc),
                    internal_edge_count=scc_internal_edges[cid],
                )
            )

        sample_cycles: list[list[str]] = []
        cycles_truncated = False
        if include_sample_cycles and self.sccs:
            sample_cycles = extract_bounded_sample_cycles(
                self.forward_adj, self.sccs, max_cycles=max_cycles
            )
            cycles_truncated = len(sample_cycles) >= max_cycles

        return scc_models, self.self_loops, sample_cycles, cycles_truncated

    def get_diagnostics(
        self,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[QuarantinedEdgeItem], list[UnresolvedDiagnosticItem], int, int]:
        """
        Returns paginated quarantined edge items and unresolved diagnostic items.
        """
        total_quarantined = len(self.quarantined_edges)
        total_unresolved = len(self.unresolved_items)
        quarantined_slice = self.quarantined_edges[offset : offset + limit]
        unresolved_slice = self.unresolved_items[offset : offset + limit]
        return quarantined_slice, unresolved_slice, total_quarantined, total_unresolved


# ---------------------------------------------------------------------------
# Thread-Safe Bounded LRU Graph Cache
# ---------------------------------------------------------------------------


class BoundedGraphCache:
    """
    Thread-safe LRU cache for immutable DependencyGraph instances.
    Keyed by (repository_id: uuid.UUID, active_graph_id: uuid.UUID).
    Bounded by max_entries = 16 (~25MB approximate memory budget).
    """

    def __init__(self, max_entries: int = 16):
        self._max_entries = max_entries
        self._cache: OrderedDict[tuple[uuid.UUID, uuid.UUID], DependencyGraph] = OrderedDict()
        self._lock = threading.RLock()

    def get(self, repo_id: uuid.UUID, graph_id: uuid.UUID) -> DependencyGraph | None:
        key = (repo_id, graph_id)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            return None

    def put(self, repo_id: uuid.UUID, graph_id: uuid.UUID, graph: DependencyGraph) -> None:
        key = (repo_id, graph_id)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            else:
                if len(self._cache) >= self._max_entries:
                    self._cache.popitem(last=False)
                self._cache[key] = graph

    def invalidate_repository(self, repo_id: uuid.UUID) -> None:
        with self._lock:
            keys_to_remove = [k for k in self._cache if k[0] == repo_id]
            for k in keys_to_remove:
                del self._cache[k]

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
