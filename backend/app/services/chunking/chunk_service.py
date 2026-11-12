import hashlib
import logging
from pathlib import Path

from app.core.config import settings
from app.services.chunking.language_chunkers import (
    LogicalBlock,
    _emit_block_pieces,
    chunk_file_content,
    normalize_lines,
)
from app.services.parser.file_parser import FileDiscoveryResult, FileParser

logger = logging.getLogger(__name__)


class ChunkService:
    CHUNK_SIZE = 1200
    CHUNK_OVERLAP = 250

    def __init__(
        self,
        max_files: int | None = None,
        max_file_size_bytes: int | None = None,
        max_total_bytes: int | None = None,
        max_chars: int | None = None,
        min_chars: int | None = None,
        overlap_chars: int | None = None,
    ):
        self.max_files = settings.INDEX_MAX_FILES if max_files is None else max_files
        self.max_file_size_bytes = (
            settings.INDEX_MAX_FILE_SIZE_BYTES
            if max_file_size_bytes is None
            else max_file_size_bytes
        )
        self.max_total_bytes = (
            settings.INDEX_MAX_TOTAL_BYTES
            if max_total_bytes is None
            else max_total_bytes
        )

        raw_max = settings.CHUNK_MAX_CHARS if max_chars is None else max_chars
        self.max_chars = max(1, int(raw_max))

        if min_chars is None:
            default_min = settings.CHUNK_MIN_CHARS
            if self.max_chars < default_min * 2:
                self.min_chars = max(0, self.max_chars // 4)
            else:
                self.min_chars = min(default_min, self.max_chars)
        else:
            self.min_chars = max(0, min(int(min_chars), self.max_chars))

        if overlap_chars is None:
            default_overlap = settings.CHUNK_OVERLAP_CHARS
            if self.max_chars < default_overlap * 2:
                self.overlap_chars = max(0, self.max_chars // 3)
            else:
                self.overlap_chars = min(default_overlap, max(0, self.max_chars - 1))
        else:
            self.overlap_chars = max(0, min(int(overlap_chars), max(0, self.max_chars - 1)))

        self.parser = FileParser(
            max_files=self.max_files,
            max_file_size_bytes=self.max_file_size_bytes,
            max_total_bytes=self.max_total_bytes,
        )

    @staticmethod
    def compute_sha256(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    @staticmethod
    def build_deterministic_chunk_id(
        repository_id: str,
        relative_path: str,
        chunk_index: int,
    ) -> str:
        raw_key = f"{repository_id}\0{relative_path}\0{chunk_index}".encode()
        digest = hashlib.sha256(raw_key).hexdigest()[:32]
        return f"chunk_{digest}"

    @staticmethod
    def build_chroma_metadata(chunk: dict, repository_name: str) -> dict[str, str | int]:
        file_path = str(chunk.get("file_path") or "")
        return {
            "repository": str(repository_name),
            "repository_id": str(chunk.get("repository_id") or repository_name),
            "file_path": file_path,
            "file_name": str(chunk.get("file_name") or Path(file_path).name),
            "file_extension": str(chunk.get("file_extension") or ""),
            "file_category": str(chunk.get("file_category") or ""),
            "language": str(chunk.get("language") or ""),
            "start_line": int(chunk.get("start_line") or 0),
            "end_line": int(chunk.get("end_line") or 0),
            "chunk_index": int(chunk.get("chunk_index") or 0),
            "chunk_type": str(chunk.get("chunk_type") or ""),
            "symbol_name": str(chunk.get("symbol_name") or ""),
            "file_hash": str(chunk.get("file_hash") or ""),
            "content_hash": str(chunk.get("content_hash") or ""),
        }

    def split_text(self, text: str) -> list[str]:
        lines = normalize_lines(text)
        if not lines:
            return []
        pieces = _emit_block_pieces(
            lines,
            LogicalBlock(start_line=1, end_line=len(lines), chunk_type="text"),
            max_chars=self.max_chars,
            min_chars=self.min_chars,
            overlap_chars=self.overlap_chars,
        )
        return [piece.content for piece in pieces]

    def create_chunks(
        self,
        repository_path: str,
        repository_id: str | None = None,
        *,
        discovery: FileDiscoveryResult | None = None,
    ) -> dict:
        discovery = (
            discovery
            if discovery is not None
            else self.parser.discover_files(repository_path)
        )
        repo_name = Path(repository_path).name
        resolved_repo_id = repository_id or repo_name

        files_processed = 0
        files_skipped = discovery.skipped_count
        total_chunks = 0
        chunk_data: list[dict] = []
        file_fingerprints: dict[str, dict[str, str | int]] = {}

        for file_info in discovery.files:
            content = self.parser.read_file(file_info.path)

            if not content or not content.strip():
                files_skipped += 1
                logger.warning(
                    "Skipping file %s: file is empty or unreadable.",
                    file_info.path,
                )
                continue

            language, pieces = chunk_file_content(
                file_path=file_info.path,
                category=file_info.category,
                content=content,
                max_chars=self.max_chars,
                min_chars=self.min_chars,
                overlap_chars=self.overlap_chars,
            )

            if not pieces:
                files_skipped += 1
                logger.warning(
                    "Skipping file %s: produced no non-empty chunks.",
                    file_info.path,
                )
                continue

            file_hash = self.compute_sha256(content)
            file_fingerprints[file_info.relative_path] = {
                "file_hash": file_hash,
                "chunk_count": len(pieces),
                "size_bytes": file_info.size_bytes,
            }

            for chunk_index, piece in enumerate(pieces):
                chunk_id = self.build_deterministic_chunk_id(
                    resolved_repo_id,
                    file_info.relative_path,
                    chunk_index,
                )
                content_hash = self.compute_sha256(piece.content)
                chunk_data.append(
                    {
                        "id": chunk_id,
                        "repository_id": resolved_repo_id,
                        "file_path": file_info.relative_path,
                        "relative_path": file_info.relative_path,
                        "file_name": file_info.path.name,
                        "file_extension": file_info.extension,
                        "extension": file_info.extension,
                        "file_category": file_info.category,
                        "category": file_info.category,
                        "language": language,
                        "start_line": piece.start_line,
                        "end_line": piece.end_line,
                        "chunk_index": chunk_index,
                        "chunk_type": piece.chunk_type,
                        "symbol_name": piece.symbol_name,
                        "file_hash": file_hash,
                        "content_hash": content_hash,
                        "content": piece.content,
                    }
                )

            files_processed += 1
            total_chunks += len(pieces)

        if files_skipped:
            logger.warning(
                "Repository '%s': processed %d file(s), skipped %d file(s).",
                repo_name,
                files_processed,
                files_skipped,
            )

        return {
            "repository_name": repo_name,
            "repository_id": resolved_repo_id,
            "files_processed": files_processed,
            "files_skipped": files_skipped,
            "chunks_created": total_chunks,
            "chunks": chunk_data,
            "file_fingerprints": file_fingerprints,
        }
