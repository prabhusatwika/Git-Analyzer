import uuid
from datetime import datetime

from sqlalchemy import DateTime, String, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    github_user_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    github_username: Mapped[str] = mapped_column(String(255), nullable=False)
    email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    connected_repositories: Mapped[list["ConnectedRepository"]] = relationship(
        "ConnectedRepository",
        back_populates="user",
        cascade="all, delete-orphan",
        order_by="ConnectedRepository.connected_at.desc()",
    )

    @property
    def connected_repository(self) -> "ConnectedRepository | None":
        """
        Backward-compatible property that returns the user's currently active repository,
        or the most recently connected repository if none is explicitly marked active.
        """
        for repo in self.connected_repositories:
            if getattr(repo, "is_active", False):
                return repo
        return self.connected_repositories[0] if self.connected_repositories else None

    @property
    def active_repository(self) -> "ConnectedRepository | None":
        """Returns the user's explicitly active repository."""
        for repo in self.connected_repositories:
            if getattr(repo, "is_active", False):
                return repo
        return self.connected_repositories[0] if self.connected_repositories else None


from app.models.connected_repository import ConnectedRepository  # noqa: E402
