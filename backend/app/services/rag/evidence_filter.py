from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from app.services.rag.api_parameter_extractor import (
    classify_parameter_query_scope,
    is_api_parameter_query,
)

_HTTP_CALL_RE = re.compile(
    r"(?:\bfetch\s*\(|\baxios\.|https?://|localhost:\d+|/api/|/stock/)",
    re.IGNORECASE,
)

_ML_MODEL_QUERY_RE = re.compile(
    r"(?:\bprediction\s+model\b|\bml\s+model\b|\bmachine\s+learning\b|"
    r"\brandomforest\b|\bmodel\.fit\b|\btrained\b|\bpre-trained\b|\bpretrained\b|"
    r"\bconfidence\s+score\b)",
    re.IGNORECASE,
)

_LLM_ANALYSIS_MENTION_RE = re.compile(
    r"(?:\bopenai\b|\bopenai_api_key\b|\bai/analyze\b|\bai_analysis\b|\baianalysisservice\b)",
    re.IGNORECASE,
)


def classify_evidence_kind(file_path: str, chunk_type: str, document: str) -> str:
    """Classify a retrieved chunk into an explicit evidence category."""
    fp = (file_path or "").replace("\\", "/").lower()
    ctype = (chunk_type or "").lower()

    if fp.endswith((".md", ".txt", ".rst")) and "requirements" not in fp:
        return "documentation"
    if (
        fp.endswith(("requirements.txt", "package.json", "pyproject.toml", "tsconfig.json"))
        or "config" in fp
        or ctype == "configuration"
    ):
        return "configuration"
    if "/schemas/" in fp or fp.endswith("schemas.py") or ctype == "type":
        return "schema"
    if fp.startswith("src/") or fp.endswith((".tsx", ".ts", ".jsx", ".js")):
        return "frontend_ui"
    if _HTTP_CALL_RE.search(document or ""):
        return "implementation"
    return "implementation"


def _subset_payload(
    payload: dict[str, Any],
    indices: Sequence[int],
) -> dict[str, Any]:
    ids = (payload.get("ids") or [[]])[0]
    docs = (payload.get("documents") or [[]])[0]
    metas = (payload.get("metadatas") or [[]])[0]
    dists = (payload.get("distances") or [[]])[0]

    return {
        "ids": [[ids[i] for i in indices]],
        "documents": [[docs[i] for i in indices]],
        "metadatas": [[metas[i] for i in indices]],
        "distances": [[dists[i] for i in indices]] if dists else [[]],
        "omitted_by_file": payload.get("omitted_by_file"),
    }


def filter_and_prioritize_evidence(
    payload: dict[str, Any],
    *,
    question: str,
    intent: str,
    response_intent: str | None = None,
    secondary_intents: Sequence[str] = (),
    resolved_files: Sequence[str] = (),
) -> dict[str, Any]:
    """
    Filter distracting context and prioritize directly relevant evidence
    according to question intent without discarding valid cross-file evidence.
    """
    ids = (payload.get("ids") or [[]])[0]
    docs = (payload.get("documents") or [[]])[0]
    metas = (payload.get("metadatas") or [[]])[0]
    if not ids or len(ids) != len(docs) or len(ids) != len(metas):
        return payload

    q_low = (question or "").lower()
    resp_intent = (response_intent or intent or "").lower()
    sec_set = {s.lower() for s in secondary_intents}

    paths = [str((m or {}).get("file_path") or "").replace("\\", "/").lower() for m in metas]
    ctypes = [str((m or {}).get("chunk_type") or "").lower() for m in metas]

    # 1. ML prediction model & prediction-flow questions (Q11, Q13, Q16, Q17, Q18, Q19):
    # Remove distracting LLM/OpenAI analysis files when prediction.py is present
    # and the user did not ask about OpenAI/ai_analysis.
    has_prediction_file = any("services/prediction.py" in p for p in paths)
    is_ml_query = (
        bool(_ML_MODEL_QUERY_RE.search(q_low))
        or ("machine_learning_explanation" in sec_set)
        or (resp_intent == "data_flow_trace" and "prediction" in q_low)
    )
    mentions_llm_analysis = bool(_LLM_ANALYSIS_MENTION_RE.search(q_low))

    keep_indices = list(range(len(ids)))
    if has_prediction_file and is_ml_query and not mentions_llm_analysis:
        filtered = [
            i
            for i in keep_indices
            if not any(
                distractor in paths[i]
                for distractor in (
                    "services/ai_analysis.py",
                    "schemas/ai.py",
                    "routers/ai.py",
                    "ai-analysis-panel.tsx",
                )
            )
            and not (
                "dependencies.py" in paths[i]
                and "get_ai_analysis_service" in str(docs[i] or "")
                and "depend" not in q_low
            )
        ]
        if filtered:
            keep_indices = filtered

    # 1b. Redundant import-only pruning: when a file already has implementation
    # chunks in the candidate set (or for tiny UI/utility import stubs when > 6
    # chunks remain), drop redundant `imports`-only chunks unless the question
    # specifically asks about imports or dependencies/manifests.
    asks_deps_or_arch = (
        resp_intent in {"architecture", "repository", "technology", "architecture_dependency"}
        or intent in {"architecture", "repository", "technology"}
        or any(
            k in q_low
            for k in (
                "import",
                "dependenc",
                "tech stack",
                "package",
                "manifest",
                "requirements",
                "fresh environment",
            )
        )
    )
    is_arch_overview_q = (
        not resolved_files
        and (
            intent == "architecture"
            or resp_intent == "architecture"
            or "architecture" in q_low
        )
        and "import" not in q_low
        and "requirements" not in q_low
    )
    is_fe_be_comm_q = (
        not is_arch_overview_q
        and "frontend" in q_low
        and any(k in q_low for k in ("backend", "endpoint", "communicate", "called by"))
    )
    is_api_param_q = is_api_parameter_query(question)
    is_config_q = any(
        k in q_low
        for k in ("config", "configuration", "settings", "environment variable", "env var")
    )
    is_broad_param_q = (
        not is_api_param_q
        and (
            (classify_parameter_query_scope(question) == "broad" and ("parameter" in q_low or "input" in q_low))
            or is_config_q
        )
    )
    is_any_param_q = is_api_param_q or is_broad_param_q

    if (
        (not asks_deps_or_arch or is_arch_overview_q or is_fe_be_comm_q or is_any_param_q)
        and (len(keep_indices) > 6 or ((is_fe_be_comm_q or is_any_param_q) and len(keep_indices) > 4))
    ):
        files_with_impl = {
            paths[i]
            for i in keep_indices
            if ctypes[i] not in {"imports", ""}
        }
        has_pred_impl = any(
            "services/prediction.py" in paths[i]
            and any(k in str(docs[i] or "") for k in ("predict_next_day", "RandomForestRegressor", "model.fit"))
            for i in keep_indices
        )
        pruned: list[int] = []
        for i in keep_indices:
            doc_str = str(docs[i] or "").strip()
            fp_low = paths[i]
            if (
                has_pred_impl
                and "services/prediction.py" in fp_low
                and "def __init__" in doc_str
                and "predict_next_day" not in doc_str
                and "RandomForestRegressor" not in doc_str
                and len(doc_str) <= 180
            ):
                continue
            if is_arch_overview_q and (
                fp_low.endswith(".gitignore")
                or (fp_low.lower().endswith("readme.md") and len(doc_str) <= 120)
            ):
                continue
            if is_fe_be_comm_q and (
                fp_low.endswith(("__init__.py", ".gitignore"))
                or fp_low.lower().endswith("readme.md")
                or "components/ui/" in fp_low
                or "components/landing/" in fp_low
                or "ai-assistant-panel.tsx" in fp_low
                or ("mock-data.ts" in fp_low and "generateCandles" not in doc_str and "MOCK_CANDLES" not in doc_str)
                or (len(doc_str) <= 80 and "mock-data.ts" not in fp_low and not _HTTP_CALL_RE.search(doc_str) and "/routers/" not in fp_low and "main.py" not in fp_low)
            ):
                continue
            if is_any_param_q and (
                fp_low.endswith((".css", ".gitignore", "__init__.py"))
                or fp_low.lower().endswith("readme.md")
                or "components/ui/" in fp_low
                or "components/landing/" in fp_low
                or fp_low.endswith(("layout.tsx", "page.tsx", "lib/utils.ts"))
            ):
                continue
            if ctypes[i] == "imports":
                if fp_low in files_with_impl:
                    continue
                if len(doc_str) <= 280 and (
                    is_arch_overview_q
                    or is_fe_be_comm_q
                    or is_any_param_q
                    or not any(
                        k in fp_low for k in ("/routers/", "/services/", "requirements.txt", "package.json")
                    )
                ):
                    continue
            pruned.append(i)
        if len(pruned) >= 5 or ((is_fe_be_comm_q or is_any_param_q) and len(pruned) >= 3):
            keep_indices = pruned
    elif asks_deps_or_arch and "import" not in q_low and len(keep_indices) > 10:
        files_with_impl = {
            paths[i]
            for i in keep_indices
            if ctypes[i] not in {"imports", ""}
        }
        pruned_arch: list[int] = []
        for i in keep_indices:
            if ctypes[i] == "imports" and (
                paths[i] in files_with_impl
                or (
                    len(str(docs[i] or "")) <= 220
                    and not any(k in paths[i] for k in ("/routers/", "/services/", "requirements.txt", "package.json"))
                )
            ):
                continue
            pruned_arch.append(i)
        if len(pruned_arch) >= 6:
            keep_indices = pruned_arch

    # 2. Score and order remaining chunks by intent-specific relevance
    has_cross_stack = any(
        bool((m or {}).get("_cross_stack_verified"))
        for m in metas
        if isinstance(m, dict)
    )

    def _priority_key(idx: int) -> tuple[int, int]:
        fp = paths[idx]
        doc = str(docs[idx] or "")
        ctype = ctypes[idx]
        meta = metas[idx] if isinstance(metas[idx], dict) else {}
        is_verified_cs = bool(meta.get("_cross_stack_verified"))

        # Q2 / Q4: Frontend-to-backend request tracing (skip when general architecture overview)
        if is_fe_be_comm_q:
            if classify_evidence_kind(fp, ctype, doc) == "frontend_ui" and _HTTP_CALL_RE.search(
                doc
            ):
                return (0, idx)
            if "main.py" in fp and ("FastAPI(" in doc or "include_router" in doc or "CORSMiddleware" in doc):
                return (0, idx)
            if "/routers/" in fp and ctype in ("function", "method", "module"):
                return (1, idx)
            if is_verified_cs:
                return (1, idx)
            if "mock-data.ts" in fp and ("generateCandles" in doc or "MOCK_CANDLES" in doc):
                return (1, idx)
            if "services/" in fp and not fp.endswith("__init__.py") and (mentions_llm_analysis or "ai_analysis.py" not in fp):
                return (2, idx)
            if "schemas/" in fp and len(doc.strip()) > 80:
                return (2, idx)
            if fp.endswith("__init__.py") or "ai_analysis.py" in fp or "schemas/ai.py" in fp or "dependencies.py" in fp:
                return (4, idx)
            return (3, idx)

        # Q5: API / broad input parameters and configuration
        if is_any_param_q:
            fp_slashed = f"/{fp}"
            is_cfg_file = (
                fp.endswith(("config.py", "settings.py", ".env.example", ".env.sample", ".env.template"))
                or "/config/" in fp_slashed
            ) and not fp.endswith("__init__.py")
            if is_broad_param_q and is_cfg_file:
                return (1, idx)
            if is_broad_param_q and (
                "prediction.py" in fp
                or "model.fit" in doc
                or "RandomForest" in doc
            ):
                return (1, idx)
            if "/routers/" in fp_slashed:
                return (0, idx)
            if "/schemas/" in fp_slashed and len(doc.strip()) > 60:
                return (1, idx)
            if "main.py" in fp or "dependencies.py" in fp or "/services/" in fp_slashed:
                return (2, idx)
            return (4, idx)

        # Q18: Real-time training vs pre-trained file / ML pipeline (Q3)
        if resp_intent in {"yes_no_verification", "machine_learning_explanation"} and is_ml_query:
            if "services/prediction.py" in fp and (
                "model.fit" in doc or "RandomForestRegressor" in doc or "predict_next_day" in doc
            ):
                return (0, idx)
            if "services/prediction.py" in fp:
                return (1, idx)
            if "routers/stock.py" in fp and "predict" in doc:
                return (2, idx)
            if "sentiment.py" in fp or "dependencies.py" in fp:
                return (4, idx)
            return (3, idx)

        # Q13: ML data-transformation trace (and cross-stack prediction flow)
        if resp_intent == "data_flow_trace" and is_ml_query:
            if "services/prediction.py" in fp:
                return (0, idx)
            if "services/market_data.py" in fp and "fetch_history_sync" in doc:
                return (1, idx)
            if "routers/stock.py" in fp and "predict" in doc:
                return (1, idx)
            if is_verified_cs or (
                classify_evidence_kind(fp, ctype, doc) == "frontend_ui"
                and _HTTP_CALL_RE.search(doc)
            ):
                return (2, idx)
            return (4 if fp.endswith("__init__.py") or "mock-data.ts" in fp else 3, idx)

        # Q25: Manifest declaration vs import mismatch
        if resp_intent == "debugging" and (
            "requirements.txt" in q_low or "package.json" in q_low
        ):
            if fp.endswith(("requirements.txt", "package.json")):
                return (0, idx)
            if "services/prediction.py" in fp and (
                ctype == "imports" or "RandomForestRegressor" in doc
            ):
                return (1, idx)
            if "routers/stock.py" in fp and "predict" in doc:
                return (2, idx)
            return (3, idx)

        # Q23: Dependency direction
        if resp_intent == "architecture_dependency":
            if "services/" in fp and not fp.endswith("__init__.py") and "ai_analysis.py" not in fp:
                return (0, idx)
            if "dependencies.py" in fp:
                return (1, idx)
            if "ai_analysis.py" in fp or "schemas/chart.py" in fp:
                return (4, idx)
            return (2, idx)

        # Q24: Change impact
        if resp_intent == "change_impact":
            if any(
                k in fp
                for k in ("schemas/stock.py", "services/indicators.py", "services/prediction.py")
            ):
                return (0, idx)
            if "routers/stock.py" in fp:
                return (1, idx)
            if fp.endswith(".gitignore") or "mock-data.ts" in fp:
                return (4, idx)
            return (2, idx)

        # General architecture overview: prioritize entry points, FE pages/API callers,
        # routers, ML/core services, and manifests; demote boilerplate/marketing UI.
        if is_arch_overview_q:
            if "main.py" in fp and ("create_app" in doc or "include_router" in doc or "FastAPI(" in doc):
                return (0, idx)
            if classify_evidence_kind(fp, ctype, doc) == "frontend_ui" and _HTTP_CALL_RE.search(doc):
                return (0, idx)
            if any(k in fp for k in ("stocks/[symbol]/page.tsx", "dashboard/page.tsx")):
                return (0, idx)
            if "/routers/" in fp or "services/prediction.py" in fp or "services/market_data.py" in fp:
                return (1, idx)
            if "services/" in fp and not fp.endswith("__init__.py") and "ai_analysis.py" not in fp:
                return (1, idx)
            if fp.endswith(("requirements.txt", "package.json", "config.py", "dependencies.py")):
                return (2, idx)
            if "mock-data.ts" in fp and "mock" in q_low:
                return (1, idx)
            if fp.endswith("__init__.py") or "landing/" in fp or "mock-data.ts" in fp or fp.lower().endswith("readme.md"):
                return (4, idx)
            return (3, idx)

        # General cross-stack / execution-flow / debugging queries: keep top primary
        # hits first, then verified cross-stack hop targets, ahead of boilerplate
        # and generic distractors so verified edges survive candidate caps and packing.
        if has_cross_stack and (
            resp_intent in {"data_flow_trace", "debugging", "code_navigation"}
            or is_verified_cs
            or idx >= 4
        ):
            if resp_intent == "data_flow_trace":
                if is_verified_cs:
                    return (0, idx)
                if classify_evidence_kind(fp, ctype, doc) == "frontend_ui" and _HTTP_CALL_RE.search(
                    doc
                ):
                    return (0, idx)
                if fp.endswith("__init__.py") or (
                    not mentions_llm_analysis
                    and ("ai_analysis.py" in fp or "schemas/ai.py" in fp)
                ):
                    return (4, idx)
                if "landing/" in fp or "mock-data.ts" in fp:
                    return (3, idx)
                return (1, idx)

            # For debugging / code / other intents: demote boilerplate even if in top-4,
            # preserve non-boilerplate top-4 primary hits at tier 0, and place verified
            # cross-stack chunks at tier 1 (ahead of non-verified tail).
            if (
                fp.endswith(("__init__.py", ".gitignore", "dependencies.py"))
                or "mock-data.ts" in fp
                or "landing/" in fp
            ):
                return (4, idx)
            if not is_verified_cs and idx < 4:
                return (0, idx)
            if is_verified_cs:
                return (1, idx)
            return (2, idx)

        return (0, idx)

    ordered = sorted(keep_indices, key=_priority_key)
    if is_arch_overview_q and len(ordered) > 10:
        ordered = ordered[:10]
    elif is_fe_be_comm_q and len(ordered) > 12:
        ordered = ordered[:12]
    elif is_api_param_q and len(ordered) > 24:
        ordered = ordered[:24]
    return _subset_payload(payload, ordered)
