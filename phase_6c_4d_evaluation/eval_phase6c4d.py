import io
import json
import os
import sqlite3
import sys
from contextlib import redirect_stdout
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

BACKEND_ROOT = Path(r"d:\git-project-finalyear\git-analyzer\backend")
sys.path.insert(0, str(BACKEND_ROOT))
os.chdir(BACKEND_ROOT)

from app.core.config import settings
from app.services.indexing.repo_profile_service import RepositoryProfileService
from app.services.rag.context_packer import pack_context
from app.services.rag.evidence_filter import filter_and_prioritize_evidence
from app.services.rag.file_detector import normalize_repo_path
from app.services.rag.question_classifier import QuestionClassifier
from app.services.rag.rag_service import (
    RAGService,
    _collect_node_files_recursive,
    _deprioritize_boilerplate_chunks,
    _expand_split_functions_and_imports,
    _filter_low_signal_architecture_chunks,
    _is_general_nl_query,
    _merge_payloads,
)
from app.services.search.bm25_service import BM25IndexService
from app.services.search.hybrid_search_service import HybridSearchService
from app.services.vectorstore.chroma_service import ChromaService

REPO_ID = "prabhusatwika/stock-price-prediction"
REPO_NAME = "stock-price-prediction"
OUT_JSON = Path(r"d:\git-project-finalyear\git-analyzer\phase_6c_4d_evaluation\phase6c4d_eval.json")

QUESTIONS = [
    ("Q1", "What is the purpose of this project, and what tech stack does it use across the frontend and backend?", ["README.md", "package.json", "backend/requirements.txt", "backend/app/main.py"]),
    ("Q2", "Explain the overall architecture of the application, including which parts of the frontend use live backend APIs versus mock data.", ["src/app/(workspace)/stocks/[symbol]/page.tsx", "src/app/(workspace)/dashboard/page.tsx", "src/lib/mock-data.ts", "backend/app/main.py"]),
    ("Q3", "What happens when a user searches for a stock symbol in the frontend search bar and selects a result?", ["src/components/dashboard/stock-search-bar.tsx", "backend/app/routers/stock.py"]),
    ("Q4", "How does the frontend communicate with the FastAPI backend, and which endpoints are actually called by the UI?", ["src/app/(workspace)/stocks/[symbol]/page.tsx", "src/components/dashboard/ai-analysis-panel.tsx", "backend/app/routers/stock.py", "backend/app/routers/ai.py"]),
    ("Q5", "Does this project implement user authentication or database persistence? If so, where?", ["backend/app/main.py", "backend/app/config.py", "package.json", "backend/requirements.txt"]),
    ("Q6", "Where is the stock price prediction logic implemented, and which router exposes it?", ["backend/app/services/prediction.py", "backend/app/routers/stock.py"]),
    ("Q7", "Which file handles stock market data retrieval and ticker symbol normalization?", ["backend/app/services/market_data.py", "backend/app/utils/ticker.py"]),
    ("Q8", "Where is news sentiment analysis performed, and how are article scores aggregated?", ["backend/app/services/news.py", "backend/app/services/sentiment.py"]),
    ("Q9", "Which components render the stock dashboard and the individual stock analysis page?", ["src/app/(workspace)/dashboard/page.tsx", "src/app/(workspace)/stocks/[symbol]/page.tsx"]),
    ("Q10", "Which backend service computes technical indicators, and which indicators are supported?", ["backend/app/services/indicators.py"]),
    ("Q11", "Trace the end-to-end flow when a user opens a stock page for a symbol (e.g., RELIANCE) up to the displayed AI prediction card.", ["src/app/(workspace)/stocks/[symbol]/page.tsx", "backend/app/routers/stock.py", "backend/app/services/prediction.py"]),
    ("Q12", "Where does historical stock OHLCV data originate, and how are bare Indian stock tickers mapped before fetching?", ["backend/app/services/market_data.py", "backend/app/utils/ticker.py"]),
    ("Q13", "How is historical price data transformed before being passed into the machine learning prediction model?", ["backend/app/services/prediction.py", "backend/app/services/indicators.py"]),
    ("Q14", "How does the POST /ai/analyze endpoint generate its response when OPENAI_API_KEY is configured versus when it is not set?", ["backend/app/routers/ai.py", "backend/app/services/ai_analysis.py"]),
    ("Q15", "What happens in the backend and frontend if the upstream yfinance data provider fails or returns empty history?", ["backend/app/services/market_data.py", "src/app/(workspace)/stocks/[symbol]/page.tsx"]),
    ("Q16", "Which machine learning algorithm is actually used for stock price prediction in the backend?", ["backend/app/services/prediction.py"]),
    ("Q17", "What exact features and target variable are passed into the prediction model?", ["backend/app/services/prediction.py"]),
    ("Q18", "Is the prediction model trained in real time on each request, or loaded from a pre-trained model file?", ["backend/app/services/prediction.py"]),
    ("Q19", "How does the prediction endpoint calculate the confidence score, and does it evaluate model accuracy (e.g., train/test split, RMSE, or R²)?", ["backend/app/services/prediction.py"]),
    ("Q20", "How does RiskService compute the composite risk score and market regime hint?", ["backend/app/services/risk.py"]),
    ("Q21", "List all API endpoints exposed by backend/app/routers/stock.py and backend/app/routers/ai.py and the service each endpoint delegates to.", ["backend/app/routers/stock.py", "backend/app/routers/ai.py"]),
    ("Q22", "How does dependency injection work in backend/app/dependencies.py, and which router endpoint bypasses it?", ["backend/app/dependencies.py", "backend/app/routers/stock.py", "backend/app/routers/ai.py"]),
    ("Q23", "What dependencies exist between PredictionService, MarketDataService, IndicatorsService, and RiskService?", ["backend/app/services/prediction.py", "backend/app/services/risk.py", "backend/app/dependencies.py"]),
    ("Q24", "Which files would need to be modified to add a new technical indicator (such as Stochastic Oscillator) to both the /indicators endpoint and the ML prediction model?", ["backend/app/services/indicators.py", "backend/app/services/prediction.py", "backend/app/schemas/stock.py"]),
    ("Q25", "Why might a GET /stock/{ticker}/prediction request fail in a fresh environment installed only from backend/requirements.txt?", ["backend/requirements.txt", "backend/app/services/prediction.py"]),
    ("Q26", "Why does the candlestick chart on /stocks/[symbol] show data even when the FastAPI backend is stopped, and what would cause it to show mock data instead of live data?", ["src/app/(workspace)/stocks/[symbol]/page.tsx", "src/components/charts/candlestick-chart.tsx", "src/lib/mock-data.ts"]),
    ("Q27", "Which files should be inspected if news sentiment analysis stops working or always returns neutral scores?", ["backend/app/services/news.py", "backend/app/services/sentiment.py", "backend/app/routers/stock.py"]),
]

# Step 2: Verify index state (read-only)
col = ChromaService().collection
all_rows = col.get(include=["metadatas"])
ids, metas = all_rows["ids"], all_rows["metadatas"]
target_metas = [m for m in metas if (m or {}).get("repository_id") == REPO_ID]
legacy_metas = [m for m in metas if not (m or {}).get("repository_id")]
bm25_path = BM25IndexService().get_index_path(REPO_ID)
conn = sqlite3.connect(str(bm25_path))
bm25_chunks = conn.execute('SELECT COUNT(*) FROM "chunks"').fetchone()[0]
conn.close()
profile = RepositoryProfileService().load_profile(REPO_ID)

index_state = {
    "total_chroma_rows": len(ids),
    "target_vectors": len(target_metas),
    "legacy_records": len(legacy_metas),
    "target_files": len({m.get("file_path") for m in target_metas}),
    "bm25_chunks": bm25_chunks,
    "duplicate_ids": len(ids) - len(set(ids)),
    "profile_total_files": profile.file_statistics.total_files if profile else None,
    "profile_skipped_files": profile.file_statistics.skipped_files if profile else None,
}
print("INDEX_STATE:", json.dumps(index_state))

rag = RAGService(search_service=HybridSearchService(), profile_service=RepositoryProfileService())
classifier = QuestionClassifier()

stages = ["A_hybrid", "C_after_depri", "D_after_arch_fe", "E_after_expand_filter", "F_packer_input", "G_final_packed"]
stage_records = {s: [] for s in stages}
per_question = []

for qid, qtext, gt in QUESTIONS:
    with redirect_stdout(io.StringIO()):
        ia = classifier.analyze(qtext)
        intent = ia.primary_intent
        resp_intent = ia.response_intent
        sec_intents = ia.secondary_intents
        report, _, _, _ = rag._resolve_file_detection(REPO_NAME, qtext, repository_id=REPO_ID)
        max_results = 20 if intent in rag.ANALYSIS_INTENTS else settings.HYBRID_TOP_K

        if report.resolved_files:
            is_single = len(report.resolved_files) == 1
            t_max = max(1, int(settings.RAG_TARGETED_MAX_CHUNKS)) if is_single else max_results
            targeted = rag.search_service.retrieve_by_files_payload(REPO_NAME, report.resolved_files, max_results=t_max, repository_id=REPO_ID)
            if intent in rag.ANALYSIS_INTENTS or resp_intent in {"debugging", "change_impact", "data_flow_trace", "yes_no_verification", "architecture_dependency"}:
                hyb = rag.search_service.search(repository_name=REPO_NAME, query=qtext, n_results=max_results, repository_id=REPO_ID)
                p_A = _merge_payloads(targeted, hyb, max_results=max_results, primary_max_results=(t_max if is_single else None))
            else:
                p_A = targeted
            p_C = p_A
            p_D = p_C
            raw_fetch_k = max_results
        else:
            raw_fetch_k = max(max_results, 20) if resp_intent in {
                "repository", "technology", "yes_no_verification", "data_flow_trace",
                "change_impact", "debugging", "machine_learning_explanation", "architecture_dependency"
            } else max_results
            p_A = rag._run_hybrid_search(
                repository_name=REPO_NAME,
                query=qtext,
                n_results=raw_fetch_k,
                apply_diversity=_is_general_nl_query(qtext, report, intent=intent, analysis_intents=rag.ANALYSIS_INTENTS),
                repository_id=REPO_ID,
            )
            p_C = _deprioritize_boilerplate_chunks(p_A, question=qtext, max_keep=None) if raw_fetch_k > max_results else p_A
            p_D = p_C
            if intent in ("architecture", "repository", "technology") and not report.is_file_specific and profile is not None:
                arch_files = [getattr(ep, "path", None) for ep in (getattr(profile, "entry_points", []) or []) if getattr(ep, "path", None)]
                arch_files += ["package.json", "next.config.ts", "backend/requirements.txt", "backend/app/config.py"]
                dt = getattr(profile, "directory_tree", None)
                if dt:
                    for f in _collect_node_files_recursive(dt):
                        if any(k in f.lower() for k in ("main.py", "layout.tsx", "page.tsx", "router", "schema", "service", "dashboard")):
                            arch_files.append(f)
                arch_target = list(dict.fromkeys(arch_files))[:14]
                if arch_target:
                    t_arch = rag.search_service.retrieve_by_files_payload(REPO_NAME, arch_target, max_results=12, repository_id=REPO_ID)
                    p_D = _merge_payloads(p_D, t_arch, max_results=max_results, primary_max_results=max(12, max_results - 6))
            q_low = qtext.lower()
            if "frontend" in q_low and any(k in q_low for k in ("backend", "endpoint", "communicate", "called by")):
                fe_res = rag._run_hybrid_search(repository_name=REPO_NAME, query="fetch http://localhost /api/ /stock/ useEffect async", n_results=8, apply_diversity=True, repository_id=REPO_ID)
                fe_res = _deprioritize_boilerplate_chunks(fe_res, question=qtext, max_keep=6)
                fe_ids = (fe_res.get("ids") or [[]])[0]
                fe_docs = (fe_res.get("documents") or [[]])[0]
                fe_metas = (fe_res.get("metadatas") or [[]])[0]
                fe_dists = (fe_res.get("distances") or [[]])[0]
                http_indices = [
                    i for i, (doc, meta) in enumerate(zip(fe_docs, fe_metas))
                    if str((meta or {}).get("file_path") or "").endswith((".ts", ".tsx", ".js", ".jsx"))
                    and any(cue in str(doc or "").lower() for cue in ("fetch(", "axios", "http://", "https://", "/stock/", "/api/"))
                ]
                if http_indices:
                    fe_http = {
                        "ids": [[fe_ids[i] for i in http_indices]],
                        "documents": [[fe_docs[i] for i in http_indices]],
                        "metadatas": [[fe_metas[i] for i in http_indices]],
                        "distances": [[fe_dists[i] if i < len(fe_dists) else 0.1 for i in http_indices]],
                    }
                    p_D = _merge_payloads(p_D, fe_http, max_results=max_results + 4)
                else:
                    p_D = _merge_payloads(p_D, fe_res, max_results=max_results + 4)

        p_E = p_D
        if resp_intent in {"yes_no_verification", "data_flow_trace", "change_impact", "debugging", "machine_learning_explanation", "code_navigation", "architecture_dependency"}:
            p_E = _expand_split_functions_and_imports(rag.search_service, repository_name=REPO_NAME, payload=p_D, repository_id=REPO_ID)
            p_E = filter_and_prioritize_evidence(p_E, question=qtext, intent=intent, response_intent=resp_intent, secondary_intents=sec_intents)
            if not report.resolved_files:
                final_candidate_cap = max(max_results, min(raw_fetch_k, max_results + 4))
                cur_ids = (p_E.get("ids") or [[]])[0]
                if len(cur_ids) > final_candidate_cap:
                    p_E = _merge_payloads(p_E, {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}, max_results=final_candidate_cap)

        p_F = _filter_low_signal_architecture_chunks(p_E) if (intent == "architecture" and not report.is_file_specific) else p_E
        packed = pack_context(
            search_results=p_F,
            default_repository=REPO_NAME,
            path_normalizer=normalize_repo_path,
            max_context_chars=settings.RAG_MAX_CONTEXT_CHARS,
            max_merged_chunk_chars=settings.RAG_MAX_MERGED_CHUNK_CHARS,
            priority_files=report.resolved_files,
        )

    def chunks_of(p):
        return [
            {
                "file_path": (m or {}).get("file_path", ""),
                "start_line": (m or {}).get("start_line"),
                "end_line": (m or {}).get("end_line"),
                "symbol_name": (m or {}).get("symbol_name"),
                "chunk_type": (m or {}).get("chunk_type"),
            }
            for m in ((p.get("metadatas") or [[]])[0])
        ]

    g_chunks = [
        {
            "file_path": u.file_path,
            "start_line": u.start_line,
            "end_line": u.end_line,
            "symbol_name": u.symbol_name,
            "truncated": u.truncated,
            "omitted_start_line": u.omitted_start_line,
            "omitted_end_line": u.omitted_end_line,
            "has_model_fit": "model.fit" in (u.content or ""),
        }
        for u in packed.units
    ]

    stage_chunks = {
        "A_hybrid": chunks_of(p_A),
        "C_after_depri": chunks_of(p_C),
        "D_after_arch_fe": chunks_of(p_D),
        "E_after_expand_filter": chunks_of(p_E),
        "F_packer_input": chunks_of(p_F),
        "G_final_packed": g_chunks,
    }
    for sname in stages:
        stage_records[sname].append((qid, gt, [c["file_path"] for c in stage_chunks[sname]]))

    gt_low = {g.lower() for g in gt}
    g_files_ordered = [c["file_path"] for c in g_chunks]
    g_unique = list(dict.fromkeys(g_files_ordered))
    gt_ranks = {g: next((i + 1 for i, f in enumerate(g_files_ordered) if f.lower() == g.lower()), None) for g in gt}
    per_question.append({
        "qid": qid,
        "intent": intent,
        "resp_intent": resp_intent,
        "resolved_files": report.resolved_files,
        "gt": gt,
        "g_unique_files": g_unique,
        "gt_ranks_in_G": gt_ranks,
        "retrieved_gt": [g for g in gt if gt_ranks[g] is not None],
        "missing_gt": [g for g in gt if gt_ranks[g] is None],
        "exclusions": [{"file": e.file_path, "reason": e.reason, "chars": e.char_count} for e in packed.exclusion_records],
        "stage_chunks": stage_chunks,
    })

metrics = {}
for sname in stages:
    any5 = any10 = any12 = all5 = all10 = all12 = all16 = all20 = 0
    mrr = p5 = p12 = 0.0
    n = len(QUESTIONS)
    for qid, gt, files in stage_records[sname]:
        gt_low = {g.lower() for g in gt}
        fl = [f.lower() for f in files]
        if set(fl[:5]) & gt_low: any5 += 1
        if set(fl[:10]) & gt_low: any10 += 1
        if set(fl[:12]) & gt_low: any12 += 1
        if gt_low.issubset(set(fl[:5])): all5 += 1
        if gt_low.issubset(set(fl[:10])): all10 += 1
        if gt_low.issubset(set(fl[:12])): all12 += 1
        if gt_low.issubset(set(fl[:16])): all16 += 1
        if gt_low.issubset(set(fl[:20])): all20 += 1
        p5 += sum(1 for f in fl[:5] if f in gt_low) / max(1, len(fl[:5]))
        p12 += sum(1 for f in fl[:12] if f in gt_low) / max(1, len(fl[:12]))
        rr = next((1.0 / idx for idx, f in enumerate(fl, 1) if f in gt_low), 0.0)
        mrr += rr
    metrics[sname] = {
        "Any@5": f"{any5}/{n} ({100*any5/n:.1f}%)",
        "Any@10": f"{any10}/{n} ({100*any10/n:.1f}%)",
        "Any@12": f"{any12}/{n} ({100*any12/n:.1f}%)",
        "All@5": f"{all5}/{n} ({100*all5/n:.1f}%)",
        "All@10": f"{all10}/{n} ({100*all10/n:.1f}%)",
        "All@12": f"{all12}/{n} ({100*all12/n:.1f}%)",
        "All@16": f"{all16}/{n} ({100*all16/n:.1f}%)",
        "All@20": f"{all20}/{n} ({100*all20/n:.1f}%)",
        "P@5": round(p5 / n, 3),
        "P@12": round(p12 / n, 3),
        "MRR": round(mrr / n, 3),
    }

OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
OUT_JSON.write_text(json.dumps({"index_state": index_state, "metrics": metrics, "per_question": per_question}, indent=2), encoding="utf-8")

for sname in stages:
    m = metrics[sname]
    print(f"{sname:22s} | Any@5={m['Any@5']} Any@10={m['Any@10']} Any@12={m['Any@12']} | All@5={m['All@5']} All@10={m['All@10']} All@12={m['All@12']} All@16={m['All@16']} All@20={m['All@20']} | P@5={m['P@5']} P@12={m['P@12']} MRR={m['MRR']}")
