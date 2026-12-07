from __future__ import annotations

import uuid

from app.services.architecture.database_schema_extractor import (
    DatabaseModel,
    MigrationFile,
    ModelRelationship,
    SchemaColumn,
    SchemaConstraint,
    SchemaIndex,
)
from app.services.architecture.database_schema_service import (
    BoundedDatabaseSchemaCache,
    DatabaseSchemaService,
    RepositoryDatabaseIndex,
)
from app.services.architecture.declaration_extractor import ExtractedDeclaration


def test_repository_database_index_queries_and_overview():
    repo_id = uuid.uuid4()
    graph_id = uuid.uuid4()

    cols1 = (
        SchemaColumn(name="id", data_type="int", is_primary_key=True),
        SchemaColumn(name="email", data_type="str", is_unique=True),
    )
    cols2 = (
        SchemaColumn(name="id", data_type="int", is_primary_key=True),
        SchemaColumn(name="title", data_type="str"),
        SchemaColumn(name="user_id", data_type="int", foreign_key_target="users.id"),
    )
    rel1 = ModelRelationship(
        relationship_name="posts",
        source_model="User",
        target_model="Post",
        relationship_type="one_to_many",
    )
    rel2 = ModelRelationship(
        relationship_name="author",
        source_model="Post",
        target_model="User",
        relationship_type="many_to_one",
        foreign_key="user_id",
    )

    m1 = DatabaseModel(
        model_id="app/models/user.py::User::10",
        model_name="User",
        table_name="users",
        orm_framework="sqlalchemy",
        file_path="app/models/user.py",
        start_line=10,
        end_line=30,
        columns=cols1,
        indexes=(SchemaIndex(name="idx_user_email", column_names=("email",)),),
        constraints=(
            SchemaConstraint(
                name="uq_user_email", constraint_type="unique", columns=("email",)
            ),
        ),
        relationships=(rel1,),
        docstring="User account entity.",
    )

    m2 = DatabaseModel(
        model_id="app/models/post.py::Post::5",
        model_name="Post",
        table_name="posts",
        orm_framework="sqlalchemy",
        file_path="app/models/post.py",
        start_line=5,
        end_line=25,
        columns=cols2,
        relationships=(rel2,),
        docstring="Blog post entry.",
    )

    mig1 = MigrationFile(
        migration_id="alembic::001_init",
        file_path="alembic/versions/001_init.py",
        orm_framework="alembic",
        version_or_name="001_init",
        order_index=1,
    )

    index = RepositoryDatabaseIndex(
        repository_id=repo_id,
        graph_id=graph_id,
        models=[m1, m2],
        migrations=[mig1],
    )

    # 1. Overview summary metrics
    ov = index.get_overview()
    assert ov["repository_id"] == str(repo_id)
    assert ov["graph_id"] == str(graph_id)
    assert ov["total_models"] == 2
    assert ov["total_tables"] == 2
    assert ov["total_columns"] == 5
    assert ov["total_relationships"] == 2
    assert ov["total_indexes"] == 1
    assert ov["total_constraints"] == 1
    assert ov["total_migrations"] == 1
    assert ov["orm_frameworks"] == {"sqlalchemy": 2}
    assert ov["total_duplicates"] == 0

    # 2. Lookup model by name, id, table
    assert index.get_model("User") == m1
    assert index.get_model("users") == m1
    assert index.get_model("app/models/user.py::User::10") == m1
    assert index.get_model("POST") == m2
    assert index.get_model("Nonexistent") is None

    # 3. List and filter models
    mods, total, is_trunc = index.list_models(orm_framework="sqlalchemy")
    assert total == 2
    assert not is_trunc
    assert len(mods) == 2

    mods_q, total_q, _ = index.list_models(query="blog")
    assert total_q == 1
    assert mods_q[0].model_name == "Post"

    mods_fp, total_fp, _ = index.list_models(file_path="app/models/user.py")
    assert total_fp == 1
    assert mods_fp[0].model_name == "User"

    # Pagination
    mods_p, total_p, is_t = index.list_models(limit=1, offset=0)
    assert total_p == 2
    assert len(mods_p) == 1
    assert is_t

    # 4. List relationships
    rels, total_r, is_tr = index.list_relationships(source_model="User")
    assert total_r == 1
    assert rels[0].target_model == "Post"

    rels_t, total_rt, _ = index.list_relationships(target_model="User")
    assert total_rt == 1
    assert rels_t[0].source_model == "Post"

    # 5. List migrations
    migs, total_m, _ = index.list_migrations(orm_framework="alembic")
    assert total_m == 1
    assert migs[0].version_or_name == "001_init"


def test_bounded_database_schema_cache():
    cache = BoundedDatabaseSchemaCache(max_entries=3)
    r1 = uuid.uuid4()
    g1 = uuid.uuid4()
    g2 = uuid.uuid4()
    r2 = uuid.uuid4()
    g3 = uuid.uuid4()
    r3 = uuid.uuid4()
    g4 = uuid.uuid4()

    idx1 = RepositoryDatabaseIndex(r1, g1, [], [])
    idx2 = RepositoryDatabaseIndex(r1, g2, [], [])
    idx3 = RepositoryDatabaseIndex(r2, g3, [], [])
    idx4 = RepositoryDatabaseIndex(r3, g4, [], [])

    cache.put(r1, g1, idx1)
    cache.put(r1, g2, idx2)
    cache.put(r2, g3, idx3)

    assert cache.get(r1, g1) == idx1
    assert cache.get(r1, g2) == idx2
    assert cache.get(r2, g3) == idx3

    # Add 4th entry -> oldest accessed evicted
    cache.put(r3, g4, idx4)
    assert cache.get(r3, g4) == idx4
    # r1, g1 should still be present because it was accessed, idx2 might be evicted
    assert len(cache._cache) == 3

    # Invalidate repository r1
    cache.invalidate_repository(r1)
    assert cache.get(r1, g1) is None
    assert cache.get(r1, g2) is None
    assert cache.get(r3, g4) == idx4

    # Clear
    cache.clear()
    assert len(cache._cache) == 0


def test_build_index_from_files_and_correlation():
    service = DatabaseSchemaService()
    repo_id = uuid.uuid4()
    graph_id = uuid.uuid4()

    files = {
        "models/author.py": """
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

class Base(DeclarativeBase):
    pass

class Author(Base):
    __tablename__ = "authors"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column()
""",
        "models/duplicate_author.py": """
from django.db import models

class DuplicateAuthor(models.Model):
    name = models.CharField(max_length=100)

    class Meta:
        db_table = "authors"
""",
        "prisma/schema.prisma": """
model Book {
  id    Int    @id @default(autoincrement())
  title String
}
""",
        "alembic/versions/0001_initial.py": """
revision = '0001_initial'
down_revision = None
""",
    }

    # Declarations from Stage 4.4
    decls = [
        ExtractedDeclaration(
            declaration_id="models/author.py::Author::5",
            name="Author",
            qualified_name="Author",
            declaration_type="class",
            file_path="models/author.py",
            start_line=6,
            end_line=10,
            docstring="Declaration docstring for Author.",
        )
    ]

    index = service.build_index_from_files(
        repository_id=repo_id,
        graph_id=graph_id,
        files_dict=files,
        declarations=decls,
    )

    assert len(index.models) == 3
    assert len(index.migrations) == 1

    # Check declaration linking and docstring inheritance
    author_m = index.get_model("Author")
    assert author_m is not None
    assert author_m.declaration_id == "models/author.py::Author::5"
    assert author_m.docstring == "Declaration docstring for Author."

    # Check duplicate table detection
    assert author_m.is_duplicate
    assert author_m.warning is not None
    assert "Duplicate model or table definition" in author_m.warning

    dup_m = index.get_model("DuplicateAuthor")
    assert dup_m is not None
    assert dup_m.is_duplicate

    # Overview duplicate count
    ov = index.get_overview()
    assert ov["total_duplicates"] == 2
    assert ov["total_warnings"] == 2
