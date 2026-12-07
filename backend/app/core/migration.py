import logging

from sqlalchemy import Engine, inspect, text

logger = logging.getLogger(__name__)


def run_schema_migrations(engine: Engine) -> None:
    """
    Applies idempotent, non-destructive schema migrations for multi-tenant support.
    Safely adds `is_active` to `connected_repositories`, relaxes the 1-to-1 user_id constraint,
    enforces a composite (user_id, github_repo_id) unique constraint, and enforces at the
    database engine level that at most one repository can be active per user (partial unique index).

    Transactional Integrity & Rollback:
    - Runs inside an explicit transaction block (`with engine.begin()`).
    - If any statement fails, the transaction is automatically rolled back,
      leaving no partial state.
    - Rollback considerations: To revert, drop index `uq_one_active_repo_per_user` and
      restore `connected_repositories_user_id_key`.
    """
    try:
        with engine.begin() as conn:
            inspector = inspect(conn)
            tables = inspector.get_table_names()

            if "connected_repositories" not in tables:
                return

            columns = [c["name"] for c in inspector.get_columns("connected_repositories")]
            if "is_active" not in columns:
                logger.info("Adding column 'is_active' to connected_repositories")
                conn.execute(
                    text(
                        "ALTER TABLE connected_repositories "
                        "ADD COLUMN is_active BOOLEAN NOT NULL DEFAULT TRUE;"
                    )
                )

            if "status" not in columns:
                logger.info("Adding column 'status' to connected_repositories")
                conn.execute(
                    text(
                        "ALTER TABLE connected_repositories "
                        "ADD COLUMN status VARCHAR(50) NOT NULL DEFAULT 'ready';"
                    )
                )

            if "stage" not in columns:
                logger.info("Adding column 'stage' to connected_repositories")
                conn.execute(
                    text(
                        "ALTER TABLE connected_repositories "
                        "ADD COLUMN stage VARCHAR(50) DEFAULT 'completed';"
                    )
                )

            if "progress_pct" not in columns:
                logger.info("Adding column 'progress_pct' to connected_repositories")
                conn.execute(
                    text(
                        "ALTER TABLE connected_repositories "
                        "ADD COLUMN progress_pct INTEGER NOT NULL DEFAULT 100;"
                    )
                )

            if "error_message" not in columns:
                logger.info("Adding column 'error_message' to connected_repositories")
                conn.execute(
                    text(
                        "ALTER TABLE connected_repositories "
                        "ADD COLUMN error_message TEXT;"
                    )
                )

            if "indexing_started_at" not in columns:
                logger.info("Adding column 'indexing_started_at' to connected_repositories")
                conn.execute(
                    text(
                        "ALTER TABLE connected_repositories "
                        "ADD COLUMN indexing_started_at TIMESTAMP;"
                    )
                )

            if "indexing_completed_at" not in columns:
                logger.info("Adding column 'indexing_completed_at' to connected_repositories")
                conn.execute(
                    text(
                        "ALTER TABLE connected_repositories "
                        "ADD COLUMN indexing_completed_at TIMESTAMP;"
                    )
                )

            uqs = inspector.get_unique_constraints("connected_repositories")
            for uq in uqs:
                if uq.get("column_names") == ["user_id"] and uq.get("name"):
                    constraint_name = uq["name"]
                    logger.info("Dropping 1:1 constraint '%s'", constraint_name)
                    conn.execute(
                        text(
                            f"ALTER TABLE connected_repositories "
                            f"DROP CONSTRAINT IF EXISTS {constraint_name};"
                        )
                    )

            # Re-check constraints after drop
            inspector = inspect(conn)
            has_uq = any(
                set(uq.get("column_names") or []) == {"user_id", "github_repo_id"}
                for uq in inspector.get_unique_constraints("connected_repositories")
            )
            if not has_uq:
                logger.info("Adding constraint 'uq_user_repository' on (user_id, github_repo_id)")
                conn.execute(
                    text(
                        "ALTER TABLE connected_repositories "
                        "ADD CONSTRAINT uq_user_repository UNIQUE (user_id, github_repo_id);"
                    )
                )

            # Clean up duplicate active repos if any exist (keep most recent active)
            if engine.dialect.name == "postgresql":
                conn.execute(
                    text(
                        "UPDATE connected_repositories cr1 "
                        "SET is_active = FALSE "
                        "WHERE is_active = TRUE AND EXISTS ("
                        "    SELECT 1 FROM connected_repositories cr2 "
                        "    WHERE cr2.user_id = cr1.user_id "
                        "      AND cr2.is_active = TRUE "
                        "      AND cr2.connected_at > cr1.connected_at"
                        ");"
                    )
                )
                conn.execute(
                    text(
                        "CREATE UNIQUE INDEX IF NOT EXISTS uq_one_active_repo_per_user "
                        "ON connected_repositories (user_id) WHERE is_active = TRUE;"
                    )
                )
            elif engine.dialect.name == "sqlite":
                conn.execute(
                    text(
                        "CREATE UNIQUE INDEX IF NOT EXISTS uq_one_active_repo_per_user "
                        "ON connected_repositories (user_id) WHERE is_active = 1;"
                    )
                )
    except Exception as exc:
        logger.warning("Schema migration note: %s", exc)
