"""Regression tests for Phase 6C.6C context optimization and citation alignment."""

from __future__ import annotations

from app.services.rag.context_packer import PackedContextUnit, format_context_unit
from app.services.rag.evidence_filter import filter_and_prioritize_evidence
from app.services.rag.prompt_service import PromptService


def test_redundant_imports_pruned_when_impl_present() -> None:
    payload = {
        "ids": [["imp1", "fn1", "fn2", "fn3", "fn4", "fn5", "stub_imp"]],
        "documents": [
            [
                "from app.services.prediction import PredictionService",
                "@router.get('/{ticker}/prediction')\ndef get_prediction(): pass",
                "class PredictionService:\n    def predict_next_day(self): pass",
                "export function InstrumentHero() { fetch('/stock/A/prediction'); }",
                "export default function StockAnalysisPage() { return <InstrumentHero />; }",
                "def fetch_history_sync(): pass",
                "import { Tooltip } from './ui';",
            ]
        ],
        "metadatas": [
            [
                {"file_path": "backend/app/routers/stock.py", "chunk_type": "imports", "start_line": 1, "end_line": 20},
                {"file_path": "backend/app/routers/stock.py", "chunk_type": "function", "start_line": 126, "end_line": 141},
                {"file_path": "backend/app/services/prediction.py", "chunk_type": "method", "start_line": 16, "end_line": 66},
                {"file_path": "src/components/dashboard/instrument-hero.tsx", "chunk_type": "function", "start_line": 17, "end_line": 54},
                {"file_path": "src/app/(workspace)/stocks/[symbol]/page.tsx", "chunk_type": "function", "start_line": 35, "end_line": 60},
                {"file_path": "backend/app/services/market_data.py", "chunk_type": "function", "start_line": 56, "end_line": 65},
                {"file_path": "src/components/ui/tooltip.tsx", "chunk_type": "imports", "start_line": 1, "end_line": 5},
            ]
        ],
        "distances": [[0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]],
    }
    filtered = filter_and_prioritize_evidence(
        payload,
        question="Trace the end-to-end flow on the stock page",
        intent="code",
        response_intent="data_flow_trace",
    )
    kept_ids = filtered["ids"][0]
    assert "imp1" not in kept_ids
    assert "stub_imp" not in kept_ids
    assert {"fn1", "fn2", "fn3", "fn4", "fn5"}.issubset(set(kept_ids))

    # When explicitly asking about imports, preserve imports chunks
    filtered_imp = filter_and_prioritize_evidence(
        payload,
        question="What imports are in routers/stock.py?",
        intent="code",
        response_intent="code",
    )
    assert "imp1" in filtered_imp["ids"][0]


def test_prediction_flow_removes_ai_analysis_distractors_preserving_chain() -> None:
    payload = {
        "ids": [["p1", "r1", "h1", "pg1", "ai1", "ai2", "dep1"]],
        "documents": [
            [
                "class PredictionService:\n    def predict_next_day(self): model.fit(X, y)",
                "def get_prediction(): return PredictionService().predict_next_day()",
                "export function InstrumentHero() { fetch('/stock/A/prediction'); }",
                "export default function StockAnalysisPage() { return <InstrumentHero />; }",
                "export function AiAnalysisPanel() { return <div>AI narrative</div>; }",
                "class AIAnalysisService:\n    def analyze(self): pass",
                "def get_ai_analysis_service(): return AIAnalysisService()",
            ]
        ],
        "metadatas": [
            [
                {"file_path": "backend/app/services/prediction.py", "chunk_type": "method", "start_line": 16, "end_line": 89},
                {"file_path": "backend/app/routers/stock.py", "chunk_type": "function", "start_line": 126, "end_line": 141},
                {"file_path": "src/components/dashboard/instrument-hero.tsx", "chunk_type": "function", "start_line": 17, "end_line": 54},
                {"file_path": "src/app/(workspace)/stocks/[symbol]/page.tsx", "chunk_type": "function", "start_line": 35, "end_line": 60},
                {"file_path": "src/components/dashboard/ai-analysis-panel.tsx", "chunk_type": "function", "start_line": 5, "end_line": 26},
                {"file_path": "backend/app/services/ai_analysis.py", "chunk_type": "method", "start_line": 25, "end_line": 48},
                {"file_path": "backend/app/dependencies.py", "chunk_type": "function", "start_line": 45, "end_line": 53},
            ]
        ],
        "distances": [[0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]],
    }
    filtered = filter_and_prioritize_evidence(
        payload,
        question="Trace the end-to-end flow up to the displayed AI prediction card.",
        intent="code",
        response_intent="data_flow_trace",
    )
    kept_ids = set(filtered["ids"][0])
    assert {"p1", "r1", "h1", "pg1"}.issubset(kept_ids)
    assert "ai1" not in kept_ids
    assert "ai2" not in kept_ids
    assert "dep1" not in kept_ids


def test_prompt_service_includes_concise_citation_alignment_and_examples() -> None:
    svc = PromptService()
    assert "Good:" in svc.SYSTEM_PROMPT and "Bad:" in svc.SYSTEM_PROMPT
    assert "same sentence" in svc.SYSTEM_PROMPT
    prompt = svc.build_code_prompt(
        context="Context 1...",
        question="How does prediction work?",
    )
    assert "Cite As:" in prompt
    assert "```" in prompt
    assert "same sentence" in prompt
    assert "Not established by the supplied context" in prompt


def test_compact_format_context_unit_preserves_metadata_and_omissions() -> None:
    unit = PackedContextUnit(
        file_path="backend/app/services/prediction.py",
        language="python",
        repository_id="repo-1",
        start_line=16,
        end_line=63,
        symbol_name="PredictionService.predict_next_day",
        chunk_type="method",
        content="def predict_next_day(self): pass",
        rank=0,
        chunk_index=0,
        truncated=True,
        omitted_start_line=64,
        omitted_end_line=89,
    )
    rendered = format_context_unit(1, unit)
    assert "Context 1" in rendered
    assert "File: backend/app/services/prediction.py" in rendered
    assert "Lines: 16-63" in rendered
    assert "Symbol: PredictionService.predict_next_day" in rendered
    assert "Cite As: [backend/app/services/prediction.py:L16-L63]" in rendered
    assert "lines 64-89 omitted" in rendered
