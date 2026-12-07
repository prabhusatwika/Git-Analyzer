from __future__ import annotations

import collections
import logging
import threading
import uuid
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session, selectinload

from app.models.architecture import ArchitectureGraphRecord
from app.models.connected_repository import ConnectedRepository
from app.services.architecture.database_schema_extractor import (
    DatabaseModel,
    DatabaseSchemaExtractor,
    MigrationFile,
    ModelRelationship,
)
from app.services.architecture.declaration_extractor import ExtractedDeclaration
from app.services.parser.file_parser import FileParser
from app.services.repository.clone_service import repository_storage_path

logger = logging.getLogger(__name__)


class RepositoryDatabaseIndex:
    """
    Immutable in-memory index of discovered database schema models, tables,
    columns, relationships, constraints, indexes, and migration files.
    """

    def __init__(
        self,
        repository_id: uuid.UUID,
        graph_id: uuid.UUID,
        models: list[DatabaseModel],
        migrations: list[MigrationFile],
    ) -> None:
        self.repository_id = repository_id
        self.graph_id = graph_id
        self.models = sorted(
            models,
            key=lambda m: (m.file_path, m.start_line, m.model_name),
        )
        self.migrations = sorted(
            migrations,
            key=lambda mf: (mf.orm_framework, mf.order_index, mf.version_or_name, mf.file_path),
        )

        self.models_by_id: dict[str, DatabaseModel] = {m.model_id: m for m in self.models}
        self.models_by_name: dict[str, DatabaseModel] = {}
        for m in self.models:
            self.models_by_name[m.model_name.lower()] = m
            if m.table_name:
                self.models_by_name[m.table_name.lower()] = m

        # Aggregate relationships across models
        all_relationships: list[ModelRelationship] = []
        for m in self.models:
            all_relationships.extend(m.relationships)
        self.relationships = sorted(
            all_relationships,
            key=lambda r: (r.source_model, r.target_model, r.relationship_name),
        )

        # Precompute summary metrics
        frameworks: dict[str, int] = collections.defaultdict(int)
        unique_tables: set[str] = set()
        duplicates_count = 0
        warnings_count = 0

        for m in self.models:
            frameworks[m.orm_framework] += 1
            if m.table_name:
                unique_tables.add(m.table_name.lower())
            if m.is_duplicate:
                duplicates_count += 1
            if m.warning:
                warnings_count += 1

        self.summary: dict[str, Any] = {
            "repository_id": str(repository_id),
            "graph_id": str(graph_id),
            "total_models": len(self.models),
            "total_tables": len(unique_tables),
            "total_columns": sum(len(m.columns) for m in self.models),
            "total_relationships": len(self.relationships),
            "total_indexes": sum(len(m.indexes) for m in self.models),
            "total_constraints": sum(len(m.constraints) for m in self.models),
            "total_migrations": len(self.migrations),
            "orm_frameworks": dict(sorted(frameworks.items())),
            "total_duplicates": duplicates_count,
            "total_warnings": warnings_count,
        }

    def list_models(
        self,
        orm_framework: str | None = None,
        query: str | None = None,
        file_path: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[DatabaseModel], int, bool]:
        """
        Filters and paginates discovered database models.
        """
        results = self.models

        if file_path:
            norm_f = file_path.replace("\\", "/").lstrip("/")
            results = [m for m in results if m.file_path == norm_f]

        if orm_framework:
            fw_lower = orm_framework.strip().lower()
            results = [m for m in results if m.orm_framework.lower() == fw_lower]

        if query:
            q_lower = query.strip().lower()
            results = [
                m
                for m in results
                if q_lower in m.model_name.lower()
                or q_lower in m.table_name.lower()
                or (m.docstring and q_lower in m.docstring.lower())
                or any(q_lower in col.name.lower() for col in m.columns)
            ]

        total = len(results)
        sliced = results[offset : offset + limit]
        is_truncated = (offset + limit) < total

        return sliced, total, is_truncated

    def get_model(self, model_name_or_id: str) -> DatabaseModel | None:
        """
        Looks up a model by model_id, model_name, or table_name.
        """
        if model_name_or_id in self.models_by_id:
            return self.models_by_id[model_name_or_id]

        target_lower = model_name_or_id.strip().lower()
        if target_lower in self.models_by_name:
            return self.models_by_name[target_lower]

        for m in self.models:
            if m.model_name.lower() == target_lower or m.table_name.lower() == target_lower:
                return m

        return None

    def list_relationships(
        self,
        source_model: str | None = None,
        target_model: str | None = None,
        relationship_type: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[ModelRelationship], int, bool]:
        """
        Filters and paginates model relationships.
        """
        results = self.relationships

        if source_model:
            src_lower = source_model.strip().lower()
            results = [r for r in results if r.source_model.lower() == src_lower]

        if target_model:
            tgt_lower = target_model.strip().lower()
            results = [r for r in results if r.target_model.lower() == tgt_lower]

        if relationship_type:
            rt_lower = relationship_type.strip().lower()
            results = [r for r in results if r.relationship_type.lower() == rt_lower]

        total = len(results)
        sliced = results[offset : offset + limit]
        is_truncated = (offset + limit) < total

        return sliced, total, is_truncated

    def list_migrations(
        self,
        orm_framework: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[MigrationFile], int, bool]:
        """
        Filters and paginates discovered migration files.
        """
        results = self.migrations

        if orm_framework:
            fw_lower = orm_framework.strip().lower()
            results = [mf for mf in results if mf.orm_framework.lower() == fw_lower]

        total = len(results)
        sliced = results[offset : offset + limit]
        is_truncated = (offset + limit) < total

        return sliced, total, is_truncated

    def get_overview(self) -> dict[str, Any]:
        """Returns the summary metrics dictionary."""
        return self.summary


class BoundedDatabaseSchemaCache:
    """Thread-safe bounded LRU cache for RepositoryDatabaseIndex objects."""

    def __init__(self, max_entries: int = 16) -> None:
        self._max_entries = max_entries
        self._cache: OrderedDict[tuple[uuid.UUID, uuid.UUID], RepositoryDatabaseIndex] = (
            OrderedDict()
        )
        self._lock = threading.Lock()

    def get(self, repo_id: uuid.UUID, graph_id: uuid.UUID) -> RepositoryDatabaseIndex | None:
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
        index: RepositoryDatabaseIndex,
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


class DatabaseSchemaService:
    """
    Coordinates database schema extraction, Stage 4.4 declaration correlation,
    duplicate table/model detection, migration discovery, and LRU caching.
    """

    def __init__(
        self,
        storage_root: Path | None = None,
        parser: FileParser | None = None,
    ) -> None:
        self.storage_root = (
            Path(storage_root).resolve() if storage_root else Path("storage/repositories").resolve()
        )
        self.parser = parser or FileParser()
        self.extractor = DatabaseSchemaExtractor()
        self.cache = BoundedDatabaseSchemaCache(max_entries=16)

    def _correlate_and_detect_duplicates(
        self,
        raw_models: list[DatabaseModel],
        raw_migrations: list[MigrationFile],
        declarations: list[ExtractedDeclaration] | None = None,
    ) -> tuple[list[DatabaseModel], list[MigrationFile]]:
        """
        Links models to Stage 4.4 declarations and flags duplicate models or tables.
        """
        decl_by_name: dict[tuple[str, str], ExtractedDeclaration] = {}
        if declarations:
            for d in declarations:
                decl_by_name[(d.file_path, d.name)] = d
                decl_by_name[(d.file_path, d.qualified_name)] = d

        # Count tables by table_name
        table_counts: dict[str, int] = collections.defaultdict(int)
        for m in raw_models:
            if m.table_name:
                table_counts[m.table_name.lower()] += 1

        processed_models: list[DatabaseModel] = []
        for m in raw_models:
            is_dup = False
            warning = m.warning

            if m.table_name and table_counts[m.table_name.lower()] > 1:
                is_dup = True
                dup_msg = f"Duplicate model or table definition for table '{m.table_name}'"
                warning = f"{warning}; {dup_msg}" if warning else dup_msg

            # Correlate declaration
            decl_match = decl_by_name.get((m.file_path, m.model_name))
            decl_id = m.declaration_id
            docstring = m.docstring

            if decl_match:
                decl_id = decl_match.declaration_id
                if not docstring and decl_match.docstring:
                    docstring = decl_match.docstring

            processed_models.append(
                replace(
                    m,
                    declaration_id=decl_id,
                    docstring=docstring,
                    is_duplicate=is_dup,
                    warning=warning,
                )
            )

        # De-duplicate migrations by migration_id
        mig_map: dict[str, MigrationFile] = {}
        for mf in raw_migrations:
            mig_map[mf.migration_id] = mf

        return processed_models, list(mig_map.values())

    def get_database_index(
        self,
        db: Session,
        repository: ConnectedRepository,
        declarations: list[ExtractedDeclaration] | None = None,
    ) -> RepositoryDatabaseIndex | None:
        """
        Retrieves or constructs the RepositoryDatabaseIndex for the active graph of the repository.
        """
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

        # Eagerly load graph nodes
        graph_record = (
            db.query(ArchitectureGraphRecord)
            .options(selectinload(ArchitectureGraphRecord.nodes))
            .filter(ArchitectureGraphRecord.id == active_graph.id)
            .first()
        )
        if not graph_record:
            return None

        repo_dir = repository_storage_path(
            self.storage_root,
            repository.name,
            f"github-repository-id:{repository.github_repo_id}",
        )
        raw_models: list[DatabaseModel] = []
        raw_migrations: list[MigrationFile] = []
        scanned_files: set[str] = set()

        file_nodes = [n for n in graph_record.nodes if n.node_type == "file"]
        for f_node in file_nodes:
            file_path = f_node.file_path
            abs_path = repo_dir / file_path
            if not abs_path.is_file():
                continue

            scanned_files.add(file_path.replace("\\", "/").lstrip("/"))
            try:
                content = self.parser.read_file(abs_path)
                m_list, mig_list = self.extractor.extract(content, file_path)
                raw_models.extend(m_list)
                raw_migrations.extend(mig_list)
            except Exception as e:
                logger.warning("Could not extract database schema from %s: %s", file_path, e)

        # Also search for schemas and migrations in known folders if repository directory exists
        if repo_dir.is_dir():
            patterns = [
                "**/*.prisma",
                "**/*.sql",
                "**/migrations/*.py",
                "**/versions/*.py",
                "**/prisma/migrations/**/*.sql",
                "**/migrations/*.sql",
            ]
            for pat in patterns:
                for match_p in repo_dir.glob(pat):
                    if match_p.is_file():
                        rel_str = str(match_p.relative_to(repo_dir)).replace("\\", "/").lstrip("/")
                        if rel_str not in scanned_files:
                            scanned_files.add(rel_str)
                            try:
                                content = self.parser.read_file(match_p)
                                m_list, mig_list = self.extractor.extract(content, rel_str)
                                raw_models.extend(m_list)
                                raw_migrations.extend(mig_list)
                            except Exception as e:
                                logger.warning(
                                    "Could not read migration file %s: %s",
                                    rel_str,
                                    e,
                                )

        processed_models, processed_migrations = self._correlate_and_detect_duplicates(
            raw_models=raw_models,
            raw_migrations=raw_migrations,
            declarations=declarations,
        )

        index = RepositoryDatabaseIndex(
            repository_id=repository.id,
            graph_id=active_graph.id,
            models=processed_models,
            migrations=processed_migrations,
        )
        self.cache.put(repository.id, active_graph.id, index)
        return index

    def build_index_from_files(
        self,
        repository_id: uuid.UUID,
        graph_id: uuid.UUID,
        files_dict: dict[str, str],
        declarations: list[ExtractedDeclaration] | None = None,
    ) -> RepositoryDatabaseIndex:
        """
        Builds a RepositoryDatabaseIndex directly from an in-memory dictionary of files,
        ideal for unit testing and standalone schema analysis.
        """
        raw_models: list[DatabaseModel] = []
        raw_migrations: list[MigrationFile] = []

        for file_path, content in files_dict.items():
            norm_path = file_path.replace("\\", "/").lstrip("/")
            m_list, mig_list = self.extractor.extract(content, norm_path)
            raw_models.extend(m_list)
            raw_migrations.extend(mig_list)

        processed_models, processed_migrations = self._correlate_and_detect_duplicates(
            raw_models=raw_models,
            raw_migrations=raw_migrations,
            declarations=declarations,
        )

        index = RepositoryDatabaseIndex(
            repository_id=repository_id,
            graph_id=graph_id,
            models=processed_models,
            migrations=processed_migrations,
        )
        self.cache.put(repository_id, graph_id, index)
        return index
