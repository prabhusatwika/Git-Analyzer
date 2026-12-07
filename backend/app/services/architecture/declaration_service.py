from __future__ import annotations

import collections
import json
import logging
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.orm import Session, selectinload

from app.models.architecture import (
    ArchitectureEdgeRecord,
    ArchitectureGraphRecord,
)
from app.models.connected_repository import ConnectedRepository
from app.services.architecture.declaration_extractor import (
    DeclarationExtractor,
    ExtractedDeclaration,
)
from app.services.parser.file_parser import FileParser
from app.services.repository.clone_service import repository_storage_path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeclarationConnection:
    """Represents a connection between a dependency edge and a target declaration."""

    source_file: str
    target_file: str
    symbol_name: str
    target_declaration_id: str
    target_declaration_type: str
    edge_id: str
    line_span: str
    dependency_type: str


@dataclass(frozen=True)
class FileDeclarationSummary:
    """Summary of declarations within a single file."""

    file_path: str
    total_declarations: int
    classes_count: int
    functions_count: int
    methods_count: int
    types_count: int
    declarations: tuple[ExtractedDeclaration, ...]


class RepositoryDeclarationIndex:
    """
    Immutable in-memory index of all extracted declarations and their connections
    for a specific repository architecture graph.
    """

    def __init__(
        self,
        repository_id: uuid.UUID,
        graph_id: uuid.UUID,
        declarations: list[ExtractedDeclaration],
        edges: list[ArchitectureEdgeRecord],
    ) -> None:
        self.repository_id = repository_id
        self.graph_id = graph_id

        # Index by declaration_id
        self.declarations_by_id: dict[str, ExtractedDeclaration] = {
            d.declaration_id: d for d in declarations
        }

        # Index by file_path
        self.declarations_by_file: dict[str, list[ExtractedDeclaration]] = collections.defaultdict(
            list
        )
        for d in declarations:
            self.declarations_by_file[d.file_path].append(d)

        # Sort each file's declarations deterministically
        for f_path in self.declarations_by_file:
            self.declarations_by_file[f_path].sort(
                key=lambda d: (d.start_line, d.end_line, d.qualified_name)
            )

        # Top-level declarations index: (file_path, name) -> ExtractedDeclaration
        self.top_level_index: dict[tuple[str, str], ExtractedDeclaration] = {}
        for d in declarations:
            if d.parent_name is None:
                self.top_level_index[(d.file_path, d.name)] = d

        # Resolve declaration connections from Stage 4.3 dependency edges
        self.connections: list[DeclarationConnection] = self._resolve_connections(edges)

    def _resolve_connections(
        self,
        edges: list[ArchitectureEdgeRecord],
    ) -> list[DeclarationConnection]:
        conns: list[DeclarationConnection] = []

        for edge in edges:
            if not edge.resolved_target_file or not edge.symbol_name:
                continue

            target_file = edge.resolved_target_file
            symbol = edge.symbol_name

            # Skip wildcard imports
            if symbol == "*":
                continue

            # Look up top-level declaration in target file matching symbol
            target_decl = self.top_level_index.get((target_file, symbol))
            if target_decl is not None:
                line_span = "unknown"
                if edge.evidence:
                    ev = edge.evidence[0]
                    line_span = f"{ev.start_line}-{ev.end_line}"
                elif edge.meta_info:
                    try:
                        meta = json.loads(edge.meta_info)
                        if "line_span" in meta:
                            line_span = str(meta["line_span"])
                    except Exception:
                        pass

                conns.append(
                    DeclarationConnection(
                        source_file=edge.source_file,
                        target_file=target_file,
                        symbol_name=symbol,
                        target_declaration_id=target_decl.declaration_id,
                        target_declaration_type=target_decl.declaration_type,
                        edge_id=edge.edge_id,
                        line_span=line_span,
                        dependency_type=edge.dependency_type,
                    )
                )

        conns.sort(key=lambda c: (c.source_file, c.target_file, c.symbol_name, c.edge_id))
        return conns

    def list_declarations(
        self,
        file_path: str | None = None,
        declaration_type: str | None = None,
        visibility: str | None = None,
        query: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[ExtractedDeclaration], int, bool]:
        """
        Filters and paginates declarations across the repository.
        Returns (matched_slice, total_matched, is_truncated).
        """
        candidates: list[ExtractedDeclaration]
        if file_path:
            candidates = self.declarations_by_file.get(file_path, [])
        else:
            candidates = list(self.declarations_by_id.values())

        filtered: list[ExtractedDeclaration] = []
        q_lower = query.strip().lower() if query and query.strip() else None

        for d in candidates:
            if declaration_type and d.declaration_type != declaration_type:
                continue
            if visibility and d.visibility != visibility:
                continue
            if q_lower:
                if q_lower not in d.name.lower() and q_lower not in d.qualified_name.lower():
                    continue
            filtered.append(d)

        filtered.sort(key=lambda d: (d.file_path, d.start_line, d.end_line, d.qualified_name))
        total = len(filtered)
        paginated = filtered[offset : offset + limit]
        is_truncated = total > (offset + len(paginated))

        return paginated, total, is_truncated

    def get_file_summary(self, file_path: str) -> FileDeclarationSummary:
        decls = self.declarations_by_file.get(file_path, [])
        classes_cnt = sum(1 for d in decls if d.declaration_type == "class")
        functions_cnt = sum(
            1
            for d in decls
            if d.declaration_type in {"function", "async_function", "arrow_function"}
        )
        methods_cnt = sum(
            1
            for d in decls
            if d.declaration_type
            in {
                "method",
                "async_method",
                "constructor",
                "class_method",
                "static_method",
                "property",
                "getter",
                "setter",
            }
        )
        types_cnt = sum(
            1 for d in decls if d.declaration_type in {"interface", "type_alias", "enum"}
        )

        return FileDeclarationSummary(
            file_path=file_path,
            total_declarations=len(decls),
            classes_count=classes_cnt,
            functions_count=functions_cnt,
            methods_count=methods_cnt,
            types_count=types_cnt,
            declarations=tuple(decls),
        )

    def list_connections(
        self,
        file_path: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[DeclarationConnection], int, bool]:
        if file_path:
            filtered = [
                c
                for c in self.connections
                if c.source_file == file_path or c.target_file == file_path
            ]
        else:
            filtered = self.connections

        total = len(filtered)
        paginated = filtered[offset : offset + limit]
        is_truncated = total > (offset + len(paginated))
        return paginated, total, is_truncated


class BoundedDeclarationCache:
    """Thread-safe LRU cache for immutable RepositoryDeclarationIndex instances."""

    def __init__(self, max_entries: int = 16) -> None:
        self._max_entries = max_entries
        self._cache: OrderedDict[tuple[uuid.UUID, uuid.UUID], RepositoryDeclarationIndex] = (
            OrderedDict()
        )
        self._lock = threading.RLock()

    def get(self, repo_id: uuid.UUID, graph_id: uuid.UUID) -> RepositoryDeclarationIndex | None:
        key = (repo_id, graph_id)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            return None

    def put(
        self,
        repo_id: uuid.UUID,
        graph_id: uuid.UUID,
        index: RepositoryDeclarationIndex,
    ) -> None:
        key = (repo_id, graph_id)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            else:
                if len(self._cache) >= self._max_entries:
                    self._cache.popitem(last=False)
                self._cache[key] = index

    def invalidate_repository(self, repo_id: uuid.UUID) -> None:
        with self._lock:
            keys_to_remove = [k for k in self._cache if k[0] == repo_id]
            for k in keys_to_remove:
                del self._cache[k]

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


class DeclarationMappingService:
    """Orchestrates declaration extraction, relationship mapping, and caching."""

    def __init__(
        self,
        storage_root: Path | None = None,
        parser: FileParser | None = None,
    ) -> None:
        self.storage_root = (
            Path(storage_root).resolve() if storage_root else Path("storage/repositories").resolve()
        )
        self.parser = parser or FileParser()
        self.extractor = DeclarationExtractor()
        self.cache = BoundedDeclarationCache(max_entries=16)

    def get_declaration_index(
        self,
        db: Session,
        repository: ConnectedRepository,
    ) -> RepositoryDeclarationIndex | None:
        """
        Retrieves or constructs the RepositoryDeclarationIndex for the
        active graph of the repository.
        """
        # Find active graph
        active_graph = (
            db.query(ArchitectureGraphRecord)
            .filter(
                ArchitectureGraphRecord.connected_repository_id == repository.id,
                ArchitectureGraphRecord.status == "active",
            )
            .order_by(ArchitectureGraphRecord.created_at.desc())
            .first()
        )
        if not active_graph:
            return None

        # Check cache
        cached = self.cache.get(repository.id, active_graph.id)
        if cached is not None:
            return cached

        # Eagerly load nodes and edges
        graph_record = (
            db.query(ArchitectureGraphRecord)
            .options(
                selectinload(ArchitectureGraphRecord.nodes),
                selectinload(ArchitectureGraphRecord.edges).selectinload(
                    ArchitectureEdgeRecord.evidence
                ),
            )
            .filter(ArchitectureGraphRecord.id == active_graph.id)
            .first()
        )
        if not graph_record:
            return None

        # Extract declarations from repository files on disk
        repo_dir = repository_storage_path(
            self.storage_root,
            repository.name,
            f"github-repository-id:{repository.github_repo_id}",
        )
        declarations: list[ExtractedDeclaration] = []

        file_nodes = [n for n in graph_record.nodes if n.node_type == "file"]
        for f_node in file_nodes:
            file_path = f_node.file_path
            abs_path = repo_dir / file_path
            if not abs_path.is_file():
                continue

            try:
                content = self.parser.read_file(abs_path)
                res = self.extractor.extract(content, file_path)
                declarations.extend(res.declarations)
            except Exception as e:
                logger.warning("Could not extract declarations from %s: %s", file_path, e)

        index = RepositoryDeclarationIndex(
            repository_id=repository.id,
            graph_id=active_graph.id,
            declarations=declarations,
            edges=graph_record.edges,
        )
        self.cache.put(repository.id, active_graph.id, index)
        return index

    def build_index_from_files(
        self,
        repository_id: uuid.UUID,
        graph_id: uuid.UUID,
        files_dict: dict[str, str],
        edges: list[ArchitectureEdgeRecord],
    ) -> RepositoryDeclarationIndex:
        """
        Directly builds a RepositoryDeclarationIndex from an in-memory dictionary of files,
        ideal for testing and standalone indexing without disk dependencies.
        """
        declarations: list[ExtractedDeclaration] = []
        for file_path, content in files_dict.items():
            norm_path = file_path.replace("\\", "/").lstrip("/")
            res = self.extractor.extract(content, norm_path)
            declarations.extend(res.declarations)

        index = RepositoryDeclarationIndex(
            repository_id=repository_id,
            graph_id=graph_id,
            declarations=declarations,
            edges=edges,
        )
        self.cache.put(repository_id, graph_id, index)
        return index
