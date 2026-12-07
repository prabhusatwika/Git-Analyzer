from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


class ArchitectureGraphRecord(Base):
    __tablename__ = "architecture_graphs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    connected_repository_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("connected_repositories.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    commit_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    schema_version: Mapped[str] = mapped_column(String(16), default="1.0", nullable=False)
    generation_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    status: Mapped[str] = mapped_column(
        String(32), default="staged", nullable=False, index=True
    )  # staged | active | superseded | failed
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    total_nodes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_edges: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    meta_info: Mapped[str | None] = mapped_column(Text, nullable=True)

    __table_args__ = (
        UniqueConstraint(
            "connected_repository_id",
            "generation_id",
            name="uq_arch_graph_repo_generation",
        ),
        Index(
            "uq_arch_graph_active_repo_schema",
            "connected_repository_id",
            "schema_version",
            unique=True,
            sqlite_where=text("status = 'active'"),
            postgresql_where=text("status = 'active'"),
        ),
    )

    connected_repository: Mapped[ConnectedRepository] = relationship(
        "ConnectedRepository", back_populates="architecture_graphs"
    )
    nodes: Mapped[list[ArchitectureNodeRecord]] = relationship(
        "ArchitectureNodeRecord",
        back_populates="graph",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    edges: Mapped[list[ArchitectureEdgeRecord]] = relationship(
        "ArchitectureEdgeRecord",
        back_populates="graph",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class ArchitectureNodeRecord(Base):
    __tablename__ = "architecture_nodes"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    graph_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("architecture_graphs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    node_id: Mapped[str] = mapped_column(String(512), nullable=False, index=True)
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    node_type: Mapped[str] = mapped_column(String(64), default="module", nullable=False)
    layer: Mapped[str] = mapped_column(String(64), default="unknown", nullable=False)
    start_line: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    end_line: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    file_hash: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    meta_info: Mapped[str | None] = mapped_column(Text, nullable=True)

    __table_args__ = (UniqueConstraint("graph_id", "node_id", name="uq_arch_node_graph_node"),)

    graph: Mapped[ArchitectureGraphRecord] = relationship(
        "ArchitectureGraphRecord", back_populates="nodes"
    )


class ArchitectureEdgeRecord(Base):
    __tablename__ = "architecture_edges"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    graph_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("architecture_graphs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    edge_id: Mapped[str] = mapped_column(String(512), nullable=False, index=True)
    source_node_id: Mapped[str] = mapped_column(String(512), nullable=False, index=True)
    target_node_id: Mapped[str | None] = mapped_column(String(512), nullable=True, index=True)
    source_file: Mapped[str] = mapped_column(String(1024), nullable=False, index=True)
    target_raw: Mapped[str] = mapped_column(String(1024), nullable=False)
    resolved_target_file: Mapped[str | None] = mapped_column(
        String(1024), nullable=True, index=True
    )
    symbol_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    dependency_type: Mapped[str] = mapped_column(String(64), default="import", nullable=False)
    resolution_status: Mapped[str] = mapped_column(String(64), default="UNRESOLVED", nullable=False)
    is_type_only: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    meta_info: Mapped[str | None] = mapped_column(Text, nullable=True)

    graph: Mapped[ArchitectureGraphRecord] = relationship(
        "ArchitectureGraphRecord", back_populates="edges"
    )
    evidence: Mapped[list[ArchitectureEvidenceRecord]] = relationship(
        "ArchitectureEvidenceRecord",
        back_populates="edge",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class ArchitectureEvidenceRecord(Base):
    __tablename__ = "architecture_evidence"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    edge_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("architecture_edges.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    evidence_type: Mapped[str] = mapped_column(
        String(64), default="SYNTACTIC_IMPORT", nullable=False
    )
    source_file: Mapped[str] = mapped_column(String(1024), nullable=False)
    start_line: Mapped[int] = mapped_column(Integer, nullable=False)
    end_line: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_snippet: Mapped[str] = mapped_column(Text, default="", nullable=False)
    confidence: Mapped[str] = mapped_column(String(32), default="VERIFIED", nullable=False)
    detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    meta_info: Mapped[str | None] = mapped_column(Text, nullable=True)

    edge: Mapped[ArchitectureEdgeRecord] = relationship(
        "ArchitectureEdgeRecord", back_populates="evidence"
    )


from app.models.connected_repository import ConnectedRepository  # noqa: E402, F401
