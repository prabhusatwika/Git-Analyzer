from unittest.mock import MagicMock

from app.services.llm.llm_service import LLMService
from app.services.rag.prompt_service import PromptService
from app.services.rag.question_classifier import QuestionClassifier
from app.services.rag.rag_service import RAGService

Q13 = (
    "How is historical price data transformed before being passed into the "
    "machine learning prediction model?"
)
Q17 = "What exact features and target variable are passed into the prediction model?"
Q18 = (
    "Is the prediction model trained in real time on each request, or loaded "
    "from a pre-trained model file?"
)
Q17 = "What exact features and target variable are passed into the prediction model?"
Q24 = (
    "Which files would need to be modified to add a new technical indicator "
    "(such as Stochastic Oscillator) to both the /indicators endpoint and the "
    "ML prediction model?"
)
Q25 = (
    "Why might a GET /stock/{ticker}/prediction request fail in a fresh "
    "environment installed only from backend/requirements.txt?"
)


def test_q18_yes_no_verification_does_not_route_to_parameters():
    qc = QuestionClassifier()
    analysis = qc.analyze(Q18)
    assert analysis.primary_intent != "parameters"
    assert analysis.response_intent == "yes_no_verification"
    assert "machine_learning_explanation" in analysis.secondary_intents

    prompt = PromptService().build_code_prompt(
        context="[1] backend/app/services/prediction.py:L58-L66\nmodel.fit(X, y)",
        question=Q18,
        intent=analysis.primary_intent,
        response_intent=analysis.response_intent,
        secondary_intents=analysis.secondary_intents,
    )
    assert Q18 in prompt
    assert "Direct Answer:" in prompt
    assert "API / request parameters" not in prompt
    assert "Hyperparameters" not in prompt


def test_q24_change_impact_routes_to_change_impact_template():
    qc = QuestionClassifier()
    analysis = qc.analyze(Q24)
    assert analysis.primary_intent != "parameters"
    assert analysis.response_intent == "change_impact"
    assert "machine_learning_explanation" in analysis.secondary_intents

    prompt = PromptService().build_code_prompt(
        context="[1] backend/app/services/indicators.py:L31-L42",
        question=Q24,
        intent=analysis.primary_intent,
        response_intent=analysis.response_intent,
        secondary_intents=analysis.secondary_intents,
    )
    assert Q24 in prompt
    assert "Files to Modify:" in prompt
    assert "Dependencies Between Modifications:" in prompt
    assert "Never invent environment variables" in prompt
    assert "API / request parameters" not in prompt


def test_q13_data_transformation_routes_to_data_flow_trace():
    qc = QuestionClassifier()
    analysis = qc.analyze(Q13)
    assert analysis.primary_intent != "parameters"
    assert analysis.response_intent == "data_flow_trace"
    assert "machine_learning_explanation" in analysis.secondary_intents

    prompt = PromptService().build_code_prompt(
        context="[1] backend/app/services/prediction.py:L25-L44",
        question=Q13,
        intent=analysis.primary_intent,
        response_intent=analysis.response_intent,
        secondary_intents=analysis.secondary_intents,
    )
    assert Q13 in prompt
    assert "Ordered Execution Steps:" in prompt
    assert "API / request parameters" not in prompt


def test_explicit_feature_question_q17_keeps_parameters_intent():
    qc = QuestionClassifier()
    analysis = qc.analyze(Q17)
    assert analysis.primary_intent == "parameters"
    assert analysis.response_intent == "parameters"

    prompt = PromptService().build_project_analysis_prompt(
        context=(
            "File: backend/app/services/prediction.py\n"
            "Cite As: [backend/app/services/prediction.py:L58-L66]\n"
            "X = features; y = target"
        ),
        question=Q17,
        intent=analysis.primary_intent,
    )
    assert "values used for X and y" in prompt
    assert "API / request parameters" not in prompt
    assert "Hyperparameters" not in prompt


def test_debugging_questions_route_to_debugging_intent():
    qc = QuestionClassifier()
    for q in (
        Q25,
        "Why does the candlestick chart show data when the backend is stopped?",
        "Which files should be inspected if news sentiment analysis stops working?",
    ):
        analysis = qc.analyze(q)
        assert analysis.primary_intent == "debugging"
        assert analysis.response_intent == "debugging"


def test_rag_service_ask_routes_q18_and_q24_without_parameter_template():
    mock_search = MagicMock()
    mock_search.list_indexed_files.return_value = ["backend/app/services/prediction.py"]
    mock_search.search.return_value = {
        "ids": [["c1"]],
        "documents": [
            [
                "model = RandomForestRegressor(n_estimators=100, random_state=42)\n"
                "model.fit(X, y)\n"
                "prediction = model.predict(latest)[0]"
            ]
        ],
        "metadatas": [
            [
                {
                    "repository_id": "acme/stock",
                    "file_path": "backend/app/services/prediction.py",
                    "language": "python",
                    "start_line": 58,
                    "end_line": 66,
                    "symbol_name": "predict_next_day",
                    "chunk_type": "method",
                }
            ]
        ],
        "distances": [[0.1]],
    }
    mock_profile_svc = MagicMock()
    mock_profile_svc.load_profile.return_value = None

    rag = RAGService(search_service=mock_search, profile_service=mock_profile_svc)
    rag.llm_service = MagicMock()
    rag.llm_service.num_ctx = 8192
    rag.llm_service.SYSTEM_PROMPT = LLMService.SYSTEM_PROMPT
    rag.llm_service.generate_answer.return_value = (
        "Direct Answer: Trained in real time on each request "
        "[backend/app/services/prediction.py:L58-L66]."
    )

    res_q18 = rag.ask("acme/stock", Q18)
    sent_q18 = rag.llm_service.generate_answer.call_args.args[0]
    assert Q18 in sent_q18
    assert "Direct Answer:" in sent_q18
    assert "API / request parameters" not in sent_q18
    assert res_q18["context_used"] == 1

    rag.llm_service.generate_answer.reset_mock()
    rag.ask("acme/stock", Q24)
    sent_q24 = rag.llm_service.generate_answer.call_args.args[0]
    assert Q24 in sent_q24
    assert "Files to Modify:" in sent_q24
    assert "API / request parameters" not in sent_q24

    rag.llm_service.generate_answer.reset_mock()
    rag.ask("acme/stock", Q17)
    sent_q17 = rag.llm_service.generate_answer.call_args.args[0]
    assert Q17 in sent_q17
    assert "which model input features and target variable" in sent_q17
    assert "API / request parameters" not in sent_q17
    assert "Hyperparameters" not in sent_q17
