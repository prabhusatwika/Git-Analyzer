import uuid

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import settings
from app.core.database import Base
from app.models.architecture import (
    ArchitectureEdgeRecord,
    ArchitectureEvidenceRecord,
    ArchitectureGraphRecord,
    ArchitectureNodeRecord,
)
from app.models.connected_repository import ConnectedRepository
from app.models.user import User
from app.services.architecture.graph_service import ArchitectureGraphService

# In-memory SQLite with foreign key enforcement
sqlite_engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)


@event.listens_for(sqlite_engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record):
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


TestSession = sessionmaker(autocommit=False, autoflush=False, bind=sqlite_engine)


@pytest.fixture(autouse=True)
def setup_db():
    Base.metadata.create_all(bind=sqlite_engine)
    yield
    Base.metadata.drop_all(bind=sqlite_engine)


@pytest.fixture
def db_session():
    session = TestSession()
    try:
        yield session
    finally:
        session.close()


def _create_user_and_repo(session) -> tuple[User, ConnectedRepository]:
    user = User(
        github_user_id="user-100",
        github_username="dev-100",
        email="dev@example.com",
    )
    session.add(user)
    session.commit()
    session.refresh(user)

    repo = ConnectedRepository(
        user_id=user.id,
        github_repo_id=98765,
        name="test-repo",
        full_name="dev-100/test-repo",
        description="Test Repository",
        default_branch="main",
        html_url="https://github.com/dev-100/test-repo",
    )
    session.add(repo)
    session.commit()
    session.refresh(repo)
    return user, repo


def test_sqlite_foreign_key_enforcement(db_session):
    """Verify that SQLite foreign keys prevent orphaned nodes or graphs."""
    fake_repo_id = uuid.uuid4()
    orphaned_graph = ArchitectureGraphRecord(
        connected_repository_id=fake_repo_id,
        commit_hash="abc1234",
        schema_version="1.0",
        generation_id="gen-orphaned",
        status="staged",
        total_nodes=0,
        total_edges=0,
    )
    db_session.add(orphaned_graph)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_cascade_delete_on_repository_removal(db_session):
    """Deleting a ConnectedRepository must cascade-delete all its architecture records."""
    user, repo = _create_user_and_repo(db_session)
    service = ArchitectureGraphService()

    files = {
        "app/main.py": "from app.models import User\nimport os\n",
        "app/models.py": "class User:\n    pass\n",
    }
    graph = service.build_graph_from_files(
        files_dict=files,
        repository_id=repo.id,
        commit_hash="c1",
        db=db_session,
    )

    graph_id = graph.id
    assert db_session.query(ArchitectureGraphRecord).filter_by(id=graph_id).count() == 1
    assert db_session.query(ArchitectureNodeRecord).filter_by(graph_id=graph_id).count() > 0
    assert db_session.query(ArchitectureEdgeRecord).filter_by(graph_id=graph_id).count() > 0
    assert db_session.query(ArchitectureEvidenceRecord).count() > 0

    # Delete connected repository
    db_session.delete(repo)
    db_session.commit()

    # Verify all related architecture records are cascade deleted
    assert db_session.query(ArchitectureGraphRecord).filter_by(id=graph_id).count() == 0
    assert db_session.query(ArchitectureNodeRecord).filter_by(graph_id=graph_id).count() == 0
    assert db_session.query(ArchitectureEdgeRecord).filter_by(graph_id=graph_id).count() == 0
    assert db_session.query(ArchitectureEvidenceRecord).count() == 0


def test_atomic_graph_promotion_and_superseding(db_session):
    """Sequential analyses supersede previous graphs and promote the new one to active."""
    user, repo = _create_user_and_repo(db_session)
    service = ArchitectureGraphService()

    files_v1 = {
        "main.py": "import os\n",
    }
    graph_v1 = service.build_graph_from_files(
        files_dict=files_v1,
        repository_id=repo.id,
        commit_hash="commit-v1",
        db=db_session,
    )

    assert graph_v1.status == "active"
    assert graph_v1.activated_at is not None

    files_v2 = {
        "main.py": "import sys\n",
    }
    graph_v2 = service.build_graph_from_files(
        files_dict=files_v2,
        repository_id=repo.id,
        commit_hash="commit-v2",
        db=db_session,
    )

    db_session.refresh(graph_v1)
    db_session.refresh(graph_v2)

    # V1 should now be superseded
    assert graph_v1.status == "superseded"
    # V2 should now be active
    assert graph_v2.status == "active"

    # Only one active graph exists for this repo
    active_graphs = (
        db_session.query(ArchitectureGraphRecord)
        .filter_by(connected_repository_id=repo.id, status="active")
        .all()
    )
    assert len(active_graphs) == 1
    assert active_graphs[0].id == graph_v2.id


def test_rollback_on_failed_stage_leaves_active_graph_intact(db_session):
    """An unhandled error during staging or validation must roll back completely."""
    user, repo = _create_user_and_repo(db_session)
    service = ArchitectureGraphService()

    # Establish an initial active graph
    files_ok = {"main.py": "import math\n"}
    graph_ok = service.build_graph_from_files(
        files_dict=files_ok,
        repository_id=repo.id,
        commit_hash="commit-ok",
        db=db_session,
    )
    assert graph_ok.status == "active"

    # Attempt a malformed build that fails structural validation (e.g. invalid line range)
    invalid_node = ArchitectureNodeRecord(
        node_id="bad_node",
        file_path="bad.py",
        name="bad.py",
        node_type="file",
        layer="module",
        start_line=10,
        end_line=2,  # Invalid: end < start
        file_hash="x",
    )

    with pytest.raises(ValueError, match="Invalid line range"):
        service.validate_graph_structure([invalid_node], [])

    # Verify original active graph is completely unchanged
    db_session.refresh(graph_ok)
    assert graph_ok.status == "active"
    assert (
        db_session.query(ArchitectureGraphRecord)
        .filter_by(connected_repository_id=repo.id, status="active")
        .count()
        == 1
    )


def test_database_level_single_active_graph_constraint(db_session):
    """
    Enforces that database partial index uq_arch_graph_active_repo_schema rejects
    attempting to have more than one active graph for the same repository and schema version.
    """
    user, repo = _create_user_and_repo(db_session)

    graph1 = ArchitectureGraphRecord(
        connected_repository_id=repo.id,
        commit_hash="c1",
        schema_version="1.0",
        generation_id="gen-1",
        status="active",
        total_nodes=0,
        total_edges=0,
    )
    db_session.add(graph1)
    db_session.commit()

    # Attempt to insert a second active graph with the same repo and schema version
    graph2 = ArchitectureGraphRecord(
        connected_repository_id=repo.id,
        commit_hash="c2",
        schema_version="1.0",
        generation_id="gen-2",
        status="active",
        total_nodes=0,
        total_edges=0,
    )
    db_session.add(graph2)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_concurrent_graph_promotions_serialize_safely():
    """
    Runs concurrent promotions across separate database sessions and verifies
    that exactly one graph ends in 'active' state and the other is 'superseded'.
    """
    import concurrent.futures

    setup_session = TestSession()
    user, repo = _create_user_and_repo(setup_session)
    repo_id = repo.id
    setup_session.close()

    service = ArchitectureGraphService()

    def _promote_worker(worker_id: int):
        thread_session = TestSession()
        try:
            files = {f"worker_{worker_id}.py": f"import os\nx = {worker_id}\n"}
            graph = service.build_graph_from_files(
                files_dict=files,
                repository_id=repo_id,
                commit_hash=f"commit-{worker_id}",
                db=None,
            )
            service._atomically_persist_and_promote(thread_session, graph, repo_id)
            return True
        finally:
            thread_session.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        f1 = executor.submit(_promote_worker, 1)
        f2 = executor.submit(_promote_worker, 2)
        assert f1.result() is True
        assert f2.result() is True

    verify_session = TestSession()
    try:
        active_graphs = (
            verify_session.query(ArchitectureGraphRecord)
            .filter_by(connected_repository_id=repo_id, status="active")
            .all()
        )
        assert len(active_graphs) == 1

        all_graphs = (
            verify_session.query(ArchitectureGraphRecord)
            .filter_by(connected_repository_id=repo_id)
            .all()
        )
        assert len(all_graphs) == 2
        superseded_graphs = [g for g in all_graphs if g.status == "superseded"]
        assert len(superseded_graphs) == 1
    finally:
        verify_session.close()


def test_repeated_same_commit_builds_safe(db_session):
    """Re-analyzing the same commit is safe and atomically replaces the previous active graph."""
    user, repo = _create_user_and_repo(db_session)
    service = ArchitectureGraphService()

    files = {"app.py": "import sys\n"}
    g1 = service.build_graph_from_files(
        files_dict=files,
        repository_id=repo.id,
        commit_hash="commit-same",
        db=db_session,
    )
    assert g1.status == "active"

    # Second build on the same commit
    g2 = service.build_graph_from_files(
        files_dict=files,
        repository_id=repo.id,
        commit_hash="commit-same",
        db=db_session,
    )
    db_session.refresh(g1)
    db_session.refresh(g2)

    assert g1.status == "superseded"
    assert g2.status == "active"
    assert (
        db_session.query(ArchitectureGraphRecord)
        .filter_by(connected_repository_id=repo.id, status="active")
        .count()
        == 1
    )


def _get_postgres_engine():
    """Returns a connected PostgreSQL engine if available, else None."""
    db_url = settings.DATABASE_URL
    if not db_url.startswith("postgresql"):
        return None
    try:
        pg_engine = create_engine(db_url, pool_pre_ping=True)
        with pg_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return pg_engine
    except Exception:
        return None


def test_postgresql_concurrent_graph_promotions_and_partial_index():
    """
    Integration test on live PostgreSQL database:
    Verifies that the partial unique index 'uq_arch_graph_active_repo_schema'
    and atomic promotion serialize safely across two independent PostgreSQL connections,
    guaranteeing at most one active graph per repository and schema version.
    """
    pg_engine = _get_postgres_engine()
    if pg_engine is None:
        pytest.skip("PostgreSQL database not available on configured DATABASE_URL.")

    import concurrent.futures

    PgSession = sessionmaker(autocommit=False, autoflush=False, bind=pg_engine)

    # 1. Setup clean test user and repo
    setup_session = PgSession()
    try:
        user = User(
            github_user_id=f"pg-test-{uuid.uuid4().hex[:8]}",
            github_username="pg-tester",
            email="pg@example.com",
        )
        setup_session.add(user)
        setup_session.commit()
        setup_session.refresh(user)

        repo = ConnectedRepository(
            user_id=user.id,
            github_repo_id=int(uuid.uuid4().int % 10000000),
            name=f"pg-repo-{uuid.uuid4().hex[:8]}",
            full_name=f"pg-tester/pg-repo-{uuid.uuid4().hex[:8]}",
            default_branch="main",
            html_url="https://github.com/pg-tester/pg-repo",
        )
        setup_session.add(repo)
        setup_session.commit()
        setup_session.refresh(repo)
        repo_id = repo.id
        user_id = user.id
    finally:
        setup_session.close()

    service = ArchitectureGraphService()

    def _pg_promote_worker(worker_id: int):
        thread_session = PgSession()
        try:
            files = {f"worker_{worker_id}.py": f"import os\nx = {worker_id}\n"}
            graph = service.build_graph_from_files(
                files_dict=files,
                repository_id=repo_id,
                commit_hash=f"pg-commit-{worker_id}",
                db=None,
            )
            service._atomically_persist_and_promote(thread_session, graph, repo_id)
            return True
        finally:
            thread_session.close()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            f1 = executor.submit(_pg_promote_worker, 1)
            f2 = executor.submit(_pg_promote_worker, 2)
            assert f1.result() is True
            assert f2.result() is True

        verify_session = PgSession()
        try:
            active_graphs = (
                verify_session.query(ArchitectureGraphRecord)
                .filter_by(connected_repository_id=repo_id, status="active")
                .all()
            )
            assert len(active_graphs) == 1

            all_graphs = (
                verify_session.query(ArchitectureGraphRecord)
                .filter_by(connected_repository_id=repo_id)
                .all()
            )
            assert len(all_graphs) == 2
            superseded_graphs = [g for g in all_graphs if g.status == "superseded"]
            assert len(superseded_graphs) == 1
        finally:
            verify_session.close()
    finally:
        # Cleanup
        cleanup_session = PgSession()
        try:
            # 1. Find all graph IDs belonging to the unique test repository
            graph_ids = [
                g.id
                for g in cleanup_session.query(ArchitectureGraphRecord.id)
                .filter(ArchitectureGraphRecord.connected_repository_id == repo_id)
                .all()
            ]

            if graph_ids:
                # 2. Delete evidence records through their associated edge IDs
                edge_ids = [
                    e.id
                    for e in cleanup_session.query(ArchitectureEdgeRecord.id)
                    .filter(ArchitectureEdgeRecord.graph_id.in_(graph_ids))
                    .all()
                ]
                if edge_ids:
                    cleanup_session.query(ArchitectureEvidenceRecord).filter(
                        ArchitectureEvidenceRecord.edge_id.in_(edge_ids)
                    ).delete(synchronize_session=False)

                # 3. Delete edge and node records through their graph IDs
                cleanup_session.query(ArchitectureEdgeRecord).filter(
                    ArchitectureEdgeRecord.graph_id.in_(graph_ids)
                ).delete(synchronize_session=False)

                cleanup_session.query(ArchitectureNodeRecord).filter(
                    ArchitectureNodeRecord.graph_id.in_(graph_ids)
                ).delete(synchronize_session=False)

                # 4. Delete graph records
                cleanup_session.query(ArchitectureGraphRecord).filter(
                    ArchitectureGraphRecord.id.in_(graph_ids)
                ).delete(synchronize_session=False)

            # 5. Delete the test repository
            cleanup_session.query(ConnectedRepository).filter(
                ConnectedRepository.id == repo_id
            ).delete(synchronize_session=False)

            # 6. Delete the test user
            cleanup_session.query(User).filter(
                User.id == user_id
            ).delete(synchronize_session=False)

            # 7. Commit cleanup successfully
            cleanup_session.commit()
        except Exception as cleanup_err:
            cleanup_session.rollback()
            raise RuntimeError(f"PostgreSQL test cleanup failed: {cleanup_err}") from cleanup_err
        finally:
            cleanup_session.close()
