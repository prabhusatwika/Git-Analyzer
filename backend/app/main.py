from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from app.api.v1.router import api_router
from app.core.config import settings
from app.core.database import SessionLocal, init_db
from app.core.rate_limit import RateLimitMiddleware
from app.services.indexing.indexing_coordinator import coordinator, recover_stale_indexing_jobs
from app.services.repository.clone_service import CloneService


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    recover_stale_indexing_jobs(SessionLocal, validate_completed_artifacts=True)
    try:
        yield
    finally:
        coordinator.wait_for_shutdown()


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    docs_url="/docs" if settings.ENABLE_DOCS else None,
    redoc_url="/redoc" if settings.ENABLE_DOCS else None,
    lifespan=lifespan,
)

app.add_middleware(RateLimitMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix=settings.API_V1_PREFIX)


@app.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/ready")
@app.get(f"{settings.API_V1_PREFIX}/health/ready")
async def readiness_check() -> dict[str, str]:
    """
    Readiness probe verifying database connectivity and filesystem storage writeability.
    """
    # 1. Database check
    try:
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database readiness check failed: {exc}",
        )

    # 2. Storage writeability check
    try:
        storage_dir = Path(CloneService().STORAGE_DIRECTORY).parent
        storage_dir.mkdir(parents=True, exist_ok=True)
        probe_file = storage_dir / ".ready_probe"
        probe_file.write_text("ok", encoding="utf-8")
        probe_file.unlink(missing_ok=True)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Storage readiness check failed: {exc}",
        )

    return {
        "status": "ready",
        "database": "connected",
        "storage": "writable",
        "environment": settings.ENVIRONMENT,
    }
