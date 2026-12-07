import hashlib
import json
import logging
import math
import os
import re
import shutil
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.services.chunking.chunk_service import ChunkService

logger = logging.getLogger(__name__)

_STOP_WORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "should",
        "that",
        "the",
        "these",
        "this",
        "those",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "with",
        "would",
    }
)

# Match file paths / dotted names / hyphenated identifiers / code identifiers
_RAW_TOKEN_RE = re.compile(
    r"[A-Za-z0-9_]+(?:[./-][A-Za-z0-9_]+)*|\.[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*"
)
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _safe_slug_for_repo(repository_id: str) -> str:
    cleaned = repository_id.strip() or "repository"
    slug = re.sub(r"[^A-Za-z0-9._-]+", "__", cleaned).strip("._-") or "repo"
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:12]
    return f"{slug[:60]}__{digest}"


def _is_meaningful_token(token: str) -> bool:
    if not token or token in _STOP_WORDS:
        return False
    if len(token) == 1:
        # Ignore single alphabetic characters (e.g. loop variables), keep digits if present
        return token.isdigit()
    return any(ch.isalnum() for ch in token)


def _split_identifier_parts(ident: str) -> list[str]:
    parts: list[str] = []
    for chunk in ident.split("_"):
        if not chunk:
            continue
        camel_parts = _CAMEL_BOUNDARY_RE.split(chunk)
        for sub in camel_parts:
            low = sub.lower()
            if _is_meaningful_token(low):
                parts.append(low)
    return parts


def tokenize_code(text: str) -> list[str]:
    """
    Tokenize source code, identifiers, file paths, and queries for BM25 indexing.

    Preserves exact lowercased compound paths, dotted filenames, and full
    identifiers (e.g. `src/auth/tokens.py`, `getUserProfile`, `calculate_tax_rate`)
    while also emitting camelCase, PascalCase, snake_case, and path sub-tokens.
    """
    if not text:
        return []

    tokens: list[str] = []
    for raw in _RAW_TOKEN_RE.findall(text):
        cleaned = raw.strip("./-")
        lower_raw = raw.lower()
        lower_cleaned = cleaned.lower()

        emitted_for_span: list[str] = []

        # Keep leading dotted filenames like `.env.example` as a whole token
        if raw.startswith(".") and len(lower_raw) >= 2 and lower_raw not in _STOP_WORDS:
            emitted_for_span.append(lower_raw)
        elif _is_meaningful_token(lower_cleaned):
            emitted_for_span.append(lower_cleaned)

        # Split paths, dotted names, and hyphenated segments into identifier pieces
        segments = [seg for seg in re.split(r"[./-]+", cleaned) if seg]
        if len(segments) > 1:
            for seg in segments:
                low_seg = seg.lower()
                if _is_meaningful_token(low_seg) and low_seg not in emitted_for_span:
                    emitted_for_span.append(low_seg)
                for part in _split_identifier_parts(seg):
                    if part not in emitted_for_span or part != low_seg:
                        if part != low_seg and part != lower_cleaned:
                            emitted_for_span.append(part)
        elif segments:
            seg = segments[0]
            for part in _split_identifier_parts(seg):
                if part != lower_cleaned:
                    emitted_for_span.append(part)

        tokens.extend(emitted_for_span)

    return tokens


@dataclass(frozen=True)
class BM25SearchHit:
    chunk_id: str
    document: str
    metadata: dict[str, Any]
    score: float
    matched_tokens: tuple[str, ...] = field(default_factory=tuple)


class BM25IndexService:
    """
    Persistent per-repository code-aware Okapi BM25 search service backed by SQLite.
    """

    def __init__(
        self,
        storage_dir: str | Path | None = None,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        default_top_k: int | None = None,
    ) -> None:
        if k1 <= 0.0:
            raise ValueError("BM25 parameter k1 must be positive.")
        if not (0.0 <= b <= 1.0):
            raise ValueError("BM25 parameter b must be in [0.0, 1.0].")

        self.storage_dir = Path(settings.BM25_STORAGE_DIR if storage_dir is None else storage_dir)
        self.k1 = float(k1)
        self.b = float(b)
        resolved_top_k = settings.BM25_TOP_K if default_top_k is None else default_top_k
        if resolved_top_k < 1:
            raise ValueError("BM25 default_top_k must be at least 1.")
        self.default_top_k = int(resolved_top_k)

    def get_index_path(self, repository_id: str) -> Path:
        return self.storage_dir / _safe_slug_for_repo(repository_id) / "bm25_index.sqlite3"

    def has_index(self, repository_id: str) -> bool:
        return self.get_index_path(repository_id).is_file()

    def is_index_valid(self, repository_id: str) -> bool:
        """Checks index integrity and repository metadata without modifying the file."""
        index_path = self.get_index_path(repository_id)
        if not index_path.is_file():
            return False

        try:
            conn = sqlite3.connect(str(index_path))
            try:
                integrity = conn.execute("PRAGMA integrity_check").fetchone()
                if not integrity or integrity[0] != "ok":
                    return False

                metadata = dict(conn.execute("SELECT key, value FROM meta").fetchall())
                if metadata.get("repository_id") != repository_id:
                    return False

                expected_docs = int(metadata.get("total_docs", "-1"))
                actual_docs = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
                return expected_docs == actual_docs
            finally:
                conn.close()
        except (OSError, sqlite3.Error, TypeError, ValueError):
            logger.warning("BM25 index for '%s' is missing or invalid.", repository_id)
            return False

    def count_documents(self, repository_id: str) -> int:
        index_path = self.get_index_path(repository_id)
        if not index_path.is_file():
            return 0
        conn = sqlite3.connect(str(index_path))
        try:
            row = conn.execute("SELECT value FROM meta WHERE key = 'total_docs'").fetchone()
            return int(row[0]) if row else 0
        except sqlite3.Error as exc:
            logger.warning("Failed to count BM25 docs for '%s': %s", repository_id, exc)
            return 0
        finally:
            conn.close()

    def list_indexed_files(self, repository_id: str) -> list[str]:
        index_path = self.get_index_path(repository_id)
        if not index_path.is_file():
            return []
        conn = sqlite3.connect(str(index_path))
        try:
            meta_rows = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            if meta_rows.get("repository_id") != repository_id:
                return []
            rows = conn.execute(
                "SELECT DISTINCT file_path FROM chunks WHERE file_path != '' ORDER BY file_path ASC"
            ).fetchall()
            return [str(row[0]).replace("\\", "/") for row in rows if row[0]]
        except sqlite3.Error as exc:
            logger.warning("Failed to list BM25 indexed files for '%s': %s", repository_id, exc)
            return []
        finally:
            conn.close()

    def get_chunks_by_file_paths(
        self,
        repository_id: str,
        file_paths: list[str] | tuple[str, ...],
    ) -> list[BM25SearchHit]:
        normalized_targets = [
            str(fp).strip().replace("\\", "/").lstrip("./") for fp in file_paths if str(fp).strip()
        ]
        if not normalized_targets:
            return []

        index_path = self.get_index_path(repository_id)
        if not index_path.is_file():
            return []

        conn = sqlite3.connect(str(index_path))
        try:
            meta_rows = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            if meta_rows.get("repository_id") != repository_id:
                return []

            placeholders = ",".join("?" for _ in normalized_targets)
            rows = conn.execute(
                f"""
                SELECT chunk_id, file_path, start_line, chunk_index, document, metadata_json
                FROM chunks
                WHERE REPLACE(file_path, '\\', '/') IN ({placeholders})
                ORDER BY file_path ASC, start_line ASC, chunk_index ASC, chunk_id ASC
                """,
                normalized_targets,
            ).fetchall()

            hits: list[BM25SearchHit] = []
            for chunk_id, file_path, start_line, chunk_index, document, meta_json in rows:
                metadata = json.loads(meta_json)
                hits.append(
                    BM25SearchHit(
                        chunk_id=chunk_id,
                        document=document,
                        metadata=metadata,
                        score=1.0,
                        matched_tokens=(file_path,),
                    )
                )
            return hits
        except sqlite3.Error as exc:
            logger.warning("Failed to fetch BM25 chunks by file for '%s': %s", repository_id, exc)
            return []
        finally:
            conn.close()

    def build_index(
        self,
        repository_id: str,
        repository_name: str,
        chunks: list[dict[str, Any]],
    ) -> Path:
        """
        Atomically build and persist the BM25 inverted index for `repository_id`.
        """
        target_path = self.get_index_path(repository_id)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(".sqlite3.tmp")
        if tmp_path.exists():
            tmp_path.unlink()

        chunk_rows: list[tuple[str, int, str, int, int, str, str]] = []
        df_counter: Counter[str] = Counter()
        posting_rows: list[tuple[str, str, int]] = []
        total_length = 0

        for idx, chunk in enumerate(chunks):
            chunk_id = str(chunk.get("id") or f"chunk_{idx}")
            content = str(chunk.get("content", ""))
            metadata = ChunkService.build_chroma_metadata(chunk, repository_name)
            # Ensure metadata carries resolved repository_id even if chunk omitted it
            if not metadata.get("repository_id"):
                metadata["repository_id"] = repository_id

            file_path = str(metadata.get("file_path", ""))
            symbol_name = str(metadata.get("symbol_name", ""))
            start_line = int(metadata.get("start_line", 0) or 0)
            chunk_index = int(metadata.get("chunk_index", idx) or 0)

            index_text = "\n".join(part for part in (file_path, symbol_name, content) if part)
            tokens = tokenize_code(index_text)
            doc_len = len(tokens)
            total_length += doc_len

            chunk_rows.append(
                (
                    chunk_id,
                    doc_len,
                    file_path,
                    start_line,
                    chunk_index,
                    content,
                    json.dumps(metadata, separators=(",", ":")),
                )
            )

            tf_counts = Counter(tokens)
            for term, tf in tf_counts.items():
                df_counter[term] += 1
                posting_rows.append((term, chunk_id, tf))

        total_docs = len(chunk_rows)
        avgdl = (total_length / total_docs) if total_docs > 0 else 0.0
        df_rows = [(term, df) for term, df in df_counter.items()]

        conn = sqlite3.connect(str(tmp_path))
        try:
            conn.execute("PRAGMA journal_mode=DELETE")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                """
                CREATE TABLE meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_len INTEGER NOT NULL,
                    file_path TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    document TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE df (
                    term TEXT PRIMARY KEY,
                    df INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE postings (
                    term TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    tf INTEGER NOT NULL,
                    PRIMARY KEY (term, chunk_id)
                )
                """
            )

            conn.executemany(
                "INSERT INTO meta (key, value) VALUES (?, ?)",
                [
                    ("repository_id", str(repository_id)),
                    ("repository_name", str(repository_name)),
                    ("total_docs", str(total_docs)),
                    ("avgdl", repr(avgdl)),
                    ("k1", repr(self.k1)),
                    ("b", repr(self.b)),
                ],
            )
            if chunk_rows:
                conn.executemany(
                    """
                    INSERT INTO chunks (
                        chunk_id, doc_len, file_path, start_line, chunk_index,
                        document, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    chunk_rows,
                )
            if df_rows:
                conn.executemany(
                    "INSERT INTO df (term, df) VALUES (?, ?)",
                    df_rows,
                )
            if posting_rows:
                conn.executemany(
                    "INSERT INTO postings (term, chunk_id, tf) VALUES (?, ?, ?)",
                    posting_rows,
                )
            conn.commit()
        except Exception:
            conn.close()
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        else:
            conn.close()

        os.replace(tmp_path, target_path)
        logger.debug(
            "Built BM25 index for '%s' at %s (docs=%d, unique_terms=%d).",
            repository_id,
            target_path,
            total_docs,
            len(df_rows),
        )
        return target_path

    def search(
        self,
        repository_id: str,
        query: str,
        top_k: int | None = None,
        *,
        query_expansion_enabled: bool | None = None,
    ) -> list[BM25SearchHit]:
        """
        Query the BM25 index strictly for `repository_id`.
        Returns an empty list when index or query yields no matches.
        """
        effective_top_k = self.default_top_k if top_k is None else top_k
        if effective_top_k < 1:
            return []

        effective_expansion = (
            settings.BM25_QUERY_EXPANSION_ENABLED
            if query_expansion_enabled is None
            else bool(query_expansion_enabled)
        )

        if effective_expansion:
            from app.services.search.query_expansion import prepare_bm25_query

            plan = prepare_bm25_query(query, enabled=True)
            query_term_counts: dict[str, float] = dict(plan.term_weights)
        else:
            query_tokens = tokenize_code(query)
            if not query_tokens:
                return []
            query_term_counts = {tok: float(cnt) for tok, cnt in Counter(query_tokens).items()}

        if not query_term_counts:
            return []

        index_path = self.get_index_path(repository_id)
        if not index_path.is_file():
            return []

        conn = sqlite3.connect(str(index_path))
        try:
            meta_rows = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            if meta_rows.get("repository_id") != repository_id:
                return []

            total_docs = int(meta_rows.get("total_docs", "0") or 0)
            if total_docs <= 0:
                return []

            avgdl = float(meta_rows.get("avgdl", "0.0") or 0.0)
            if avgdl <= 0.0:
                avgdl = 1.0

            unique_terms = list(query_term_counts.keys())[:500]
            placeholders = ",".join("?" for _ in unique_terms)

            df_map = dict(
                conn.execute(
                    f"SELECT term, df FROM df WHERE term IN ({placeholders})",
                    unique_terms,
                ).fetchall()
            )
            if not df_map:
                return []

            matched_terms = list(df_map.keys())
            m_placeholders = ",".join("?" for _ in matched_terms)
            posting_rows = conn.execute(
                f"""
                SELECT p.term, p.chunk_id, p.tf, c.doc_len
                FROM postings p
                JOIN chunks c ON c.chunk_id = p.chunk_id
                WHERE p.term IN ({m_placeholders})
                """,
                matched_terms,
            ).fetchall()

            if not posting_rows:
                return []

            idf_map = {
                term: math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
                for term, df in df_map.items()
            }

            scores: dict[str, float] = {}
            matched_by_chunk: dict[str, list[str]] = {}

            for term, chunk_id, tf, doc_len in posting_rows:
                idf = idf_map[term]
                q_weight = query_term_counts[term]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / avgdl))
                term_score = idf * ((tf * (self.k1 + 1.0)) / denom) * q_weight
                scores[chunk_id] = scores.get(chunk_id, 0.0) + term_score
                matched_by_chunk.setdefault(chunk_id, []).append(term)

            if not scores:
                return []

            candidate_ids = list(scores.keys())
            chunk_rows = []
            for start in range(0, len(candidate_ids), 500):
                batch_ids = candidate_ids[start : start + 500]
                c_placeholders = ",".join("?" for _ in batch_ids)
                chunk_rows.extend(
                    conn.execute(
                        f"""
                        SELECT chunk_id, file_path, start_line, chunk_index, document, metadata_json
                        FROM chunks
                        WHERE chunk_id IN ({c_placeholders})
                        """,
                        batch_ids,
                    ).fetchall()
                )

            hits: list[tuple[tuple[float, str, int, int, str], BM25SearchHit]] = []
            for chunk_id, file_path, start_line, chunk_index, document, meta_json in chunk_rows:
                score = scores[chunk_id]
                metadata = json.loads(meta_json)
                hit = BM25SearchHit(
                    chunk_id=chunk_id,
                    document=document,
                    metadata=metadata,
                    score=score,
                    matched_tokens=tuple(sorted(set(matched_by_chunk.get(chunk_id, [])))),
                )
                sort_key = (-score, file_path, int(start_line), int(chunk_index), chunk_id)
                hits.append((sort_key, hit))

            hits.sort(key=lambda item: item[0])
            return [hit for _, hit in hits[:effective_top_k]]
        finally:
            conn.close()

    def delete_index(self, repository_id: str) -> bool:
        repo_dir = self.get_index_path(repository_id).parent
        if not repo_dir.exists():
            return False
        shutil.rmtree(repo_dir)
        return True
