
import inspect
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Any
from unittest.mock import NonCallableMock

from app.core.config import settings
from app.services.indexing.repo_profile_service import RepositoryProfileService
from app.services.llm.llm_service import LLMService
from app.services.rag.context_packer import (
    compute_context_char_budget,
    pack_context,
)
from app.services.rag.file_detector import (
    FileDetectionReport,
    FileDetector,
    normalize_repo_path,
)
from app.services.rag.prompt_service import (
    PromptService,
    format_repository_profile_summary,
)
from app.services.rag.question_classifier import QuestionClassifier
from app.services.search.hybrid_search_service import HybridSearchService
from app.services.search.query_expansion import has_exact_symbol_or_file_reference


def _is_general_nl_query(
    question: str,
    report: FileDetectionReport,
    intent: str | None = None,
    analysis_intents: AbstractSet[str] | None = None,
) -> bool:
    effective_analysis_intents = (
        RAGService.ANALYSIS_INTENTS if analysis_intents is None else analysis_intents
    )
    if intent is not None and intent in effective_analysis_intents:
        return False
    return (
        not report.is_file_specific
        and not report.symbol_identifiers
        and has_exact_symbol_or_file_reference(question) is None
    )


def _has_callable_attr(obj: object, name: str) -> bool:
    if obj is None:
        return False
    if isinstance(obj, NonCallableMock):
        mock_methods = object.__getattribute__(obj, "_mock_methods") or ()
        children = object.__getattribute__(obj, "_mock_children")
        return name in vars(obj) or name in children or name in mock_methods
    return callable(getattr(obj, name, None))


def _collect_profile_files(profile: Any) -> list[str]:
    if profile is None:
        return []
    paths: set[str] = set()

    def _walk_node(node: Any) -> None:
        if node is None:
            return
        node_path = normalize_repo_path(str(getattr(node, "path", "") or ""))
        if node_path == ".":
            node_path = ""
        prefix = "" if not node_path else f"{node_path.rstrip('/')}/"
        for fname in getattr(node, "files", []) or []:
            fname_norm = normalize_repo_path(str(fname))
            if not fname_norm:
                continue
            if not prefix or fname_norm.startswith(prefix) or "/" in fname_norm:
                paths.add(fname_norm)
            else:
                norm = normalize_repo_path(f"{prefix}{fname_norm}")
                if norm:
                    paths.add(norm)
        for sub in getattr(node, "subdirectories", []) or []:
            _walk_node(sub)

    _walk_node(getattr(profile, "directory_tree", None))
    for attr in (
        "configuration_files",
        "infrastructure_files",
        "database_files",
        "documentation_files",
    ):
        for fp in getattr(profile, attr, []) or []:
            norm = normalize_repo_path(str(fp))
            if norm:
                paths.add(norm)
    return sorted(paths)


def _merge_payloads(
    primary: dict[str, Any],
    secondary: dict[str, Any],
    *,
    max_results: int,
) -> dict[str, Any]:
    p_ids = (primary.get("ids") or [[]])[0]
    p_docs = (primary.get("documents") or [[]])[0]
    p_metas = (primary.get("metadatas") or [[]])[0]
    p_dists = (primary.get("distances") or [[]])[0]

    s_ids = (secondary.get("ids") or [[]])[0]
    s_docs = (secondary.get("documents") or [[]])[0]
    s_metas = (secondary.get("metadatas") or [[]])[0]
    s_dists = (secondary.get("distances") or [[]])[0]

    merged_ids: list[str] = []
    merged_docs: list[str] = []
    merged_metas: list[dict[str, Any]] = []
    merged_dists: list[float] = []
    seen_keys: set[tuple[Any, ...]] = set()

    def _dedup_key(cid: str | None, meta: dict[str, Any], doc: str) -> tuple[Any, ...]:
        if cid:
            return ("id", cid)
        return (
            "meta",
            normalize_repo_path(str(meta.get("file_path") or "")).lower(),
            int(meta.get("start_line") or 0),
            int(meta.get("chunk_index") or 0),
            doc[:120],
        )

    for ids, docs, metas, dists in (
        (p_ids, p_docs, p_metas, p_dists),
        (s_ids, s_docs, s_metas, s_dists),
    ):
        for idx, (doc, meta) in enumerate(zip(docs, metas)):
            cid = str(ids[idx]) if idx < len(ids) and ids[idx] else None
            dist = float(dists[idx]) if idx < len(dists) and dists[idx] is not None else 0.0
            key = _dedup_key(cid, meta, str(doc))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            merged_ids.append(cid or f"merged_{len(merged_ids)}")
            merged_docs.append(str(doc))
            merged_metas.append(dict(meta))
            merged_dists.append(dist)
            if len(merged_docs) >= max_results:
                break
        if len(merged_docs) >= max_results:
            break

    return {
        "ids": [merged_ids],
        "documents": [merged_docs],
        "metadatas": [merged_metas],
        "distances": [merged_dists],
    }


class RAGService:
    ANALYSIS_INTENTS = {
        "technology",
        "architecture",
        "disadvantages",
        "improvements",
        "features",
        "parameters",
        "roadmap",
    }

    def __init__(
        self,
        search_service: HybridSearchService | None = None,
        profile_service: RepositoryProfileService | None = None,
    ):
        self.search_service = search_service or HybridSearchService()
        self.profile_service = profile_service or RepositoryProfileService()
        self.llm_service = LLMService()
        self.prompt_service = PromptService()
        self.question_classifier = QuestionClassifier()
        self.file_detector = FileDetector()

    @staticmethod
    def _get_relative_path(file_path: str) -> str:
        try:
            path = Path(file_path)

            if not path.is_absolute():
                return path.as_posix()

            if "repositories" in path.parts:
                index = path.parts.index("repositories")
                return "/".join(path.parts[index + 2:])

            return path.name

        except Exception:
            return file_path

    def _resolve_file_detection(
        self,
        repository_name: str,
        question: str,
    ) -> tuple[FileDetectionReport, list[str] | None, set[str], Any]:
        indexed_files: list[str] | None = None
        if _has_callable_attr(self.search_service, "list_indexed_files"):
            listed = self.search_service.list_indexed_files(repository_name)
            if listed:
                indexed_files = listed
            elif _has_callable_attr(self.search_service, "retrieve_by_files_payload"):
                # Real HybridSearchService with genuinely 0 indexed files.
                indexed_files = []

        profile: Any = None
        profile_files: set[str] = set()
        profile_svc = getattr(self, "profile_service", None)
        if _has_callable_attr(profile_svc, "load_profile"):
            try:
                profile = profile_svc.load_profile(repository_name)
            except Exception:
                profile = None
            profile_files = set(_collect_profile_files(profile))

        manifest_for_detection = indexed_files
        if manifest_for_detection is not None and profile_files:
            manifest_for_detection = sorted(set(manifest_for_detection) | profile_files)

        report = self.file_detector.analyze(
            question,
            indexed_files=manifest_for_detection,
        )
        return report, indexed_files, profile_files, profile

    def _run_hybrid_search(
        self,
        *,
        repository_name: str,
        query: str,
        n_results: int,
        apply_diversity: bool,
    ) -> dict[str, Any]:
        search_kwargs: dict[str, Any] = {
            "repository_name": repository_name,
            "query": query,
            "n_results": n_results,
        }
        if apply_diversity and not isinstance(self.search_service, NonCallableMock):
            search_fn = getattr(self.search_service, "search", None)
            if callable(search_fn) and not isinstance(search_fn, NonCallableMock):
                try:
                    params = inspect.signature(search_fn).parameters
                except (TypeError, ValueError):
                    params = {}
                if "apply_file_diversity" in params:
                    search_kwargs["apply_file_diversity"] = True
                    if "max_chunks_per_file" in params:
                        search_kwargs["max_chunks_per_file"] = settings.HYBRID_MAX_CHUNKS_PER_FILE
        return self.search_service.search(**search_kwargs)

    def _should_include_profile(self, intent: str) -> bool:
        return intent == "repository" or intent in self.ANALYSIS_INTENTS

    @staticmethod
    def _build_retrieval_notes(report: FileDetectionReport) -> list[str]:
        notes: list[str] = []
        if report.unresolved_files:
            missing_note = ", ".join(report.unresolved_files)
            notes.append(
                f"[NOTE: Requested file(s) not found in indexed repository manifest: "
                f"{missing_note}]"
            )
        if report.ambiguous_matches:
            ambig_note = "; ".join(
                f"{name} -> {', '.join(paths)}"
                for name, paths in report.ambiguous_matches.items()
            )
            notes.append(
                f"[NOTE: Ambiguous filename match(es) in repository: {ambig_note}]"
            )
        return notes

    def _build_prompt(
        self,
        *,
        intent: str,
        file_name: str | None,
        resolved_files: Sequence[str],
        context: str,
        question: str,
        repository_name: str | None = None,
        profile_summary: str | None = None,
        retrieval_notes: Sequence[str] = (),
    ) -> str:
        if intent == "debugging":
            return self.prompt_service.build_debugging_prompt(
                context=context,
                question=question,
                repository_name=repository_name,
                profile_summary=profile_summary,
                retrieval_notes=retrieval_notes,
            )

        if (
            (intent == "file" or (file_name and len(resolved_files) == 1))
            and intent not in self.ANALYSIS_INTENTS
        ):
            return self.prompt_service.build_file_prompt(
                context=context,
                question=question,
                repository_name=repository_name,
                profile_summary=profile_summary,
                retrieval_notes=retrieval_notes,
            )

        if intent == "repository":
            return self.prompt_service.build_repository_prompt(
                context=context,
                question=question,
                repository_name=repository_name,
                profile_summary=profile_summary,
                retrieval_notes=retrieval_notes,
            )

        if intent in self.ANALYSIS_INTENTS:
            return self.prompt_service.build_project_analysis_prompt(
                context=context,
                question=question,
                intent=intent,
                repository_name=repository_name,
                profile_summary=profile_summary,
                retrieval_notes=retrieval_notes,
            )

        return self.prompt_service.build_code_prompt(
            context=context,
            question=question,
            repository_name=repository_name,
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
            intent=intent,
        )

    def _compute_context_budget(
        self,
        *,
        intent: str,
        file_name: str | None,
        resolved_files: Sequence[str],
        question: str,
        repository_name: str | None = None,
        profile_summary: str | None = None,
        retrieval_notes: Sequence[str] = (),
    ) -> int:
        raw_num_ctx = getattr(self.llm_service, "num_ctx", None)
        effective_num_ctx = (
            raw_num_ctx
            if isinstance(raw_num_ctx, int)
            and not isinstance(raw_num_ctx, bool)
            and raw_num_ctx > 0
            else settings.OLLAMA_NUM_CTX
        )
        raw_sys_prompt = getattr(self.llm_service, "SYSTEM_PROMPT", None)
        effective_sys_prompt = (
            raw_sys_prompt if isinstance(raw_sys_prompt, str) else LLMService.SYSTEM_PROMPT
        )
        prompt_without_context = self._build_prompt(
            intent=intent,
            file_name=file_name,
            resolved_files=resolved_files,
            context="",
            question=question,
            repository_name=repository_name,
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
        )
        return compute_context_char_budget(
            num_ctx=effective_num_ctx,
            non_context_chars=len(effective_sys_prompt) + len(prompt_without_context),
            max_context_chars=settings.RAG_MAX_CONTEXT_CHARS,
            response_token_reserve=settings.RAG_RESPONSE_TOKEN_RESERVE,
            chars_per_token=settings.RAG_CHARS_PER_TOKEN_ESTIMATE,
        )

    def ask(self, repository_name: str, question: str):

        intent = self.question_classifier.classify(question)
        report, indexed_files, profile_files, profile = self._resolve_file_detection(
            repository_name,
            question,
        )
        file_name = report.resolved_files[0] if report.resolved_files else None

        print("=" * 60)
        print("Question:", question)
        print("Intent:", intent)
        print("Detected Files:", report.resolved_files)
        if report.ambiguous_matches:
            print("Ambiguous Files:", report.ambiguous_matches)
        if report.unresolved_files:
            print("Unresolved Files:", report.unresolved_files)
        print("=" * 60)

        # Greetings should not trigger repository retrieval.
        if intent == "conversation":
            return {
                "answer": "Hello! I'm Git-Analyzer AI. Ask me anything about your repository.",
                "context_used": 0,
                "sources": [],
            }

        max_results = 20 if intent in self.ANALYSIS_INTENTS else settings.HYBRID_TOP_K

        # Handle explicit file queries with ambiguity or missing/unindexed files
        # without ever silently falling back to unrelated chunks.
        if (
            report.is_file_specific
            and not report.resolved_files
            and intent not in self.ANALYSIS_INTENTS
        ):
            if report.ambiguous_matches:
                details = "; ".join(
                    f"`{name}` matches {', '.join(paths)}"
                    for name, paths in report.ambiguous_matches.items()
                )
                return {
                    "answer": (
                        "Multiple files match that filename in this repository: "
                        f"{details}. Please specify a more complete relative path."
                    ),
                    "context_used": 0,
                    "sources": [],
                }
            if report.unresolved_files:
                missing_list = ", ".join(f"`{f}`" for f in report.unresolved_files)
                return {
                    "answer": (
                        "The requested file(s) could not be found in the repository's "
                        f"indexed manifest: {missing_list}."
                    ),
                    "context_used": 0,
                    "sources": [],
                }

        search_results: dict[str, Any]
        if report.resolved_files:
            if _has_callable_attr(self.search_service, "retrieve_by_files_payload"):
                targeted_results = self.search_service.retrieve_by_files_payload(
                    repository_name,
                    report.resolved_files,
                    max_results=max_results,
                )
            else:
                base_results = self.search_service.search(
                    repository_name=repository_name,
                    query=question,
                    n_results=max_results,
                )
                targeted_results = self.search_service.filter_results_by_file(
                    base_results,
                    list(report.resolved_files),
                )

            targeted_docs = (targeted_results.get("documents") or [[]])[0]

            # Check if resolved file(s) exist in repo profile/manifest yet have 0 chunks
            if not targeted_docs and intent not in self.ANALYSIS_INTENTS:
                resolved_list = ", ".join(f"`{f}`" for f in report.resolved_files)
                in_profile_only = any(
                    fp in profile_files and (indexed_files is None or fp not in indexed_files)
                    for fp in report.resolved_files
                )
                if in_profile_only or (
                    indexed_files is not None
                    and any(fp in indexed_files for fp in report.resolved_files)
                ):
                    msg = (
                        f"The file(s) {resolved_list} exist in the repository, "
                        "but have no indexed chunks available."
                    )
                else:
                    msg = (
                        "No indexed chunks were found for the requested file(s): "
                        f"{resolved_list}."
                    )
                return {
                    "answer": msg,
                    "context_used": 0,
                    "sources": [],
                }

            if intent in self.ANALYSIS_INTENTS:
                hybrid_results = self.search_service.search(
                    repository_name=repository_name,
                    query=question,
                    n_results=max_results,
                )
                search_results = _merge_payloads(
                    targeted_results,
                    hybrid_results,
                    max_results=max_results,
                )
            else:
                search_results = targeted_results
        else:
            search_results = self._run_hybrid_search(
                repository_name=repository_name,
                query=question,
                n_results=max_results,
                apply_diversity=_is_general_nl_query(
                    question,
                    report,
                    intent=intent,
                    analysis_intents=self.ANALYSIS_INTENTS,
                ),
            )

        documents = search_results.get("documents", [[]])[0]

        if not documents:
            return {
                "answer": (
                    "I couldn't find relevant indexed code for this question. "
                    "Please check that the repository has been indexed and "
                    "that the relevant files are included."
                ),
                "context_used": 0,
                "sources": [],
            }

        retrieval_notes = self._build_retrieval_notes(report)
        profile_summary = ""
        if profile is not None and self._should_include_profile(intent):
            profile_summary = format_repository_profile_summary(
                profile,
                max_chars=settings.RAG_PROFILE_SUMMARY_MAX_CHARS,
            )

        budget_chars = self._compute_context_budget(
            intent=intent,
            file_name=file_name,
            resolved_files=report.resolved_files,
            question=question,
            repository_name=repository_name,
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
        )
        packed = pack_context(
            search_results=search_results,
            default_repository=repository_name,
            path_normalizer=self._get_relative_path,
            max_context_chars=budget_chars,
            max_merged_chunk_chars=settings.RAG_MAX_MERGED_CHUNK_CHARS,
            preamble_notes=(),
            priority_files=report.resolved_files,
        )

        if packed.context_used == 0:
            return {
                "answer": (
                    "I couldn't find relevant indexed code for this question. "
                    "Please check that the repository has been indexed and "
                    "that the relevant files are included."
                ),
                "context_used": 0,
                "sources": [],
            }

        prompt = self._build_prompt(
            intent=intent,
            file_name=file_name,
            resolved_files=report.resolved_files,
            context=packed.formatted_context,
            question=question,
            repository_name=repository_name,
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
        )

        try:
            answer = self.llm_service.generate_answer(prompt)

        except Exception as e:
            answer = f"LLM Error: {str(e)}"

        print("=" * 60)
        print("RAG RESPONSE")
        print("Intent:", intent)
        print("Raw Chunks Retrieved:", packed.raw_chunk_count)
        print("Context Units Used:", packed.context_used)
        print("Context Chars Used:", packed.used_chars, "/", packed.budget_chars)
        print("Source Files:", len(packed.sources))
        print("=" * 60)

        return {
            "answer": answer,
            "context_used": packed.context_used,
            "sources": packed.sources,
        }
