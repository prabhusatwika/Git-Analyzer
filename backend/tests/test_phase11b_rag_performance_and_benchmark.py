from __future__ import annotations

from unittest.mock import MagicMock

from app.schemas.repo_profile import DirectoryNode, FileStatistics, ReadmeSummary, RepositoryProfile
from app.services.rag.rag_service import (
    RAGService,
    _filter_low_signal_architecture_chunks,
    _get_root_level_files,
    _safe_generate_answer,
)


def _load_stock_price_profile() -> RepositoryProfile:
    # Use deterministic synthetic evidence instead of reading application storage.
    return RepositoryProfile(
        schema_version="1.0",
        repository_id="prabhusatwika/stock-price-prediction",
        repository_name="stock-price-prediction",
        languages=[],
        frameworks=[],
        technologies=[],
        databases=[],
        dependencies=[],
        package_managers=["npm", "pip"],
        directory_tree=DirectoryNode(
            name=".",
            path=".",
            file_count=7,
            directory_count=2,
            important_files=["package.json", "README.md", "next.config.ts"],
            files=[
                "package.json",
                "README.md",
                "next.config.ts",
                "tsconfig.json",
                "eslint.config.mjs",
                "postcss.config.mjs",
                ".gitignore",
            ],
            omitted_file_count=0,
            subdirectories=[
                DirectoryNode(
                    name="backend",
                    path="backend",
                    file_count=1,
                    directory_count=1,
                    important_files=["backend/requirements.txt"],
                    files=["backend/requirements.txt"],
                    omitted_file_count=0,
                    subdirectories=[
                        DirectoryNode(
                            name="app",
                            path="backend/app",
                            file_count=4,
                            directory_count=3,
                            important_files=["backend/app/main.py"],
                            files=["backend/app/main.py", "backend/app/config.py"],
                            omitted_file_count=0,
                            subdirectories=[
                                DirectoryNode(
                                    name="routers",
                                    path="backend/app/routers",
                                    file_count=3,
                                    directory_count=0,
                                    important_files=["backend/app/routers/prediction.py"],
                                    files=[
                                        "backend/app/routers/prediction.py",
                                        "backend/app/routers/stock.py",
                                    ],
                                    omitted_file_count=0,
                                ),
                                DirectoryNode(
                                    name="services",
                                    path="backend/app/services",
                                    file_count=4,
                                    directory_count=0,
                                    important_files=["backend/app/services/prediction.py"],
                                    files=[
                                        "backend/app/services/prediction.py",
                                        "backend/app/services/sentiment.py",
                                        "backend/app/services/market_data.py",
                                        "backend/app/services/indicators.py",
                                    ],
                                    omitted_file_count=0,
                                ),
                                DirectoryNode(
                                    name="schemas",
                                    path="backend/app/schemas",
                                    file_count=2,
                                    directory_count=0,
                                    important_files=["backend/app/schemas/stock.py"],
                                    files=[
                                        "backend/app/schemas/stock.py",
                                        "backend/app/schemas/ai.py",
                                    ],
                                    omitted_file_count=0,
                                ),
                            ],
                        )
                    ],
                ),
                DirectoryNode(
                    name="src",
                    path="src",
                    file_count=0,
                    directory_count=2,
                    important_files=[],
                    files=[],
                    omitted_file_count=0,
                    subdirectories=[
                        DirectoryNode(
                            name="app",
                            path="src/app",
                            file_count=3,
                            directory_count=0,
                            important_files=["src/app/layout.tsx", "src/app/page.tsx"],
                            files=["src/app/layout.tsx", "src/app/page.tsx", "src/app/globals.css"],
                            omitted_file_count=0,
                        ),
                        DirectoryNode(
                            name="components",
                            path="src/components",
                            file_count=1,
                            directory_count=4,
                            important_files=[],
                            files=["src/components/providers.tsx"],
                            omitted_file_count=0,
                            subdirectories=[
                                DirectoryNode(
                                    name="dashboard",
                                    path="src/components/dashboard",
                                    file_count=3,
                                    directory_count=0,
                                    important_files=[
                                        "src/components/dashboard/instrument-hero.tsx"
                                    ],
                                    files=[
                                        "src/components/dashboard/instrument-hero.tsx",
                                        "src/components/dashboard/ai-analysis-panel.tsx",
                                    ],
                                    omitted_file_count=0,
                                ),
                                DirectoryNode(
                                    name="landing",
                                    path="src/components/landing",
                                    file_count=2,
                                    directory_count=0,
                                    important_files=["src/components/landing/landing-sections.tsx"],
                                    files=["src/components/landing/landing-sections.tsx"],
                                    omitted_file_count=0,
                                ),
                                DirectoryNode(
                                    name="charts",
                                    path="src/components/charts",
                                    file_count=1,
                                    directory_count=0,
                                    important_files=["src/components/charts/candlestick-chart.tsx"],
                                    files=["src/components/charts/candlestick-chart.tsx"],
                                    omitted_file_count=0,
                                ),
                                DirectoryNode(
                                    name="layout",
                                    path="src/components/layout",
                                    file_count=2,
                                    directory_count=0,
                                    important_files=["src/components/layout/dashboard-shell.tsx"],
                                    files=[
                                        "src/components/layout/dashboard-shell.tsx",
                                        "src/components/layout/site-header.tsx",
                                    ],
                                    omitted_file_count=0,
                                ),
                            ],
                        ),
                    ],
                ),
            ],
        ),
        file_statistics=FileStatistics(
            total_files=35,
            total_size_bytes=100000,
            skipped_files=0,
            skipped_reasons={},
            by_category={"source": 30, "config": 5},
            by_extension={".ts": 10, ".tsx": 15, ".py": 10},
        ),
        readme=ReadmeSummary(
            path="README.md",
            title="Stock Price Prediction",
            headings=["Overview", "Architecture"],
            summary="A stock price prediction app with FastAPI and Next.js",
        ),
    )


def _load_fastapi_backend_profile() -> RepositoryProfile:
    """Synthetic profile for a dedicated Python/FastAPI service (Repository B)."""
    return RepositoryProfile(
        schema_version="1.0",
        repository_id="fastapi-org/fastapi-stock-service",
        repository_name="fastapi-stock-service",
        languages=[],
        frameworks=[],
        technologies=[],
        databases=[],
        dependencies=[],
        package_managers=["pip"],
        directory_tree=DirectoryNode(
            name=".",
            path=".",
            file_count=5,
            directory_count=2,
            important_files=["requirements.txt", "pyproject.toml", "README.md", "Dockerfile"],
            files=[
                "requirements.txt",
                "pyproject.toml",
                "README.md",
                "Dockerfile",
                ".gitignore",
            ],
            omitted_file_count=0,
            subdirectories=[
                DirectoryNode(
                    name="app",
                    path="app",
                    file_count=3,
                    directory_count=3,
                    important_files=["app/main.py", "app/config.py"],
                    files=["app/main.py", "app/config.py", "app/dependencies.py"],
                    omitted_file_count=0,
                    subdirectories=[
                        DirectoryNode(
                            name="routers",
                            path="app/routers",
                            file_count=2,
                            directory_count=0,
                            important_files=["app/routers/stocks.py"],
                            files=["app/routers/stocks.py", "app/routers/health.py"],
                            omitted_file_count=0,
                        ),
                        DirectoryNode(
                            name="services",
                            path="app/services",
                            file_count=2,
                            directory_count=0,
                            important_files=["app/services/stock_service.py"],
                            files=[
                                "app/services/stock_service.py",
                                "app/services/cache_service.py",
                            ],
                            omitted_file_count=0,
                        ),
                        DirectoryNode(
                            name="schemas",
                            path="app/schemas",
                            file_count=2,
                            directory_count=0,
                            important_files=["app/schemas/stock.py"],
                            files=["app/schemas/stock.py", "app/schemas/common.py"],
                            omitted_file_count=0,
                        ),
                    ],
                ),
                DirectoryNode(
                    name="tests",
                    path="tests",
                    file_count=2,
                    directory_count=0,
                    important_files=["tests/test_api.py"],
                    files=["tests/test_api.py", "tests/conftest.py"],
                    omitted_file_count=0,
                ),
            ],
        ),
        file_statistics=FileStatistics(
            total_files=15,
            total_size_bytes=50000,
            skipped_files=0,
            skipped_reasons={},
            by_category={"source": 12, "config": 3},
            by_extension={".py": 12, ".toml": 1, ".md": 1},
        ),
        readme=ReadmeSummary(
            path="README.md",
            title="FastAPI Stock Microservice",
            headings=["Overview", "API"],
            summary="High performance stock calculation microservice with Redis caching",
        ),
    )


# ==============================================================================
# 25-Question Benchmark Dataset Definition
# ==============================================================================

BENCHMARK_25_DATASET = [
    # 1. Repository structure
    {
        "id": "BENCH-01",
        "category": "Repository structure",
        "question": "Explain the folder structure of this repository.",
        "expected_route": "repository_structure",
        "must_include": ["backend", "src"],
        "must_not_include": ["undefined"],
    },
    {
        "id": "BENCH-02",
        "category": "Repository structure",
        "question": "What is the directory organization of the project?",
        "expected_route": "repository_structure",
        "must_include": ["backend", "src"],
        "must_not_include": ["undefined"],
    },
    # 2. Root-level files
    {
        "id": "BENCH-03",
        "category": "Root-level files",
        "question": "What are the important root-level files?",
        "expected_route": "root_level_files",
        "must_include": ["package.json", "README.md"],
        "must_not_include": ["src/app/globals.css", "backend/app/main.py"],
    },
    {
        "id": "BENCH-04",
        "category": "Root-level files",
        "question": "List the configuration and manifest files located at the root of the project.",
        "expected_route": "root_level_files",
        "must_include": ["next.config.ts", "tsconfig.json"],
        "must_not_include": ["src/components", "backend/app"],
    },
    # 3. Directory existence
    {
        "id": "BENCH-05",
        "category": "Directory existence",
        "question": "Explain the purpose of the screens folder.",
        "expected_route": "folder_inquiry",
        "is_existent": False,
        "must_include": ["screens/"],
        "must_not_include": ["screens folder contains"],
    },
    {
        "id": "BENCH-06",
        "category": "Directory existence",
        "question": "What does the controllers directory do?",
        "expected_route": "folder_inquiry",
        "is_existent": False,
        "must_include": ["controllers/"],
        "must_not_include": ["controllers folder contains"],
    },
    # 4. Folder purpose
    {
        "id": "BENCH-07",
        "category": "Folder purpose",
        "question": "What is the purpose of the services folder?",
        "expected_route": "folder_inquiry",
        "is_existent": True,
        "target_folder": "services",
        "must_include": ["services"],
        "must_not_include": ["does not exist"],
    },
    {
        "id": "BENCH-08",
        "category": "Folder purpose",
        "question": "Explain the backend routers directory.",
        "expected_route": "folder_inquiry",
        "is_existent": True,
        "target_folder": "routers",
        "must_include": ["routers"],
        "must_not_include": ["does not exist"],
    },
    {
        "id": "BENCH-09",
        "category": "Folder purpose",
        "question": "What does the components folder contain and how is it organized?",
        "expected_route": "folder_inquiry",
        "is_existent": True,
        "target_folder": "components",
        "must_include": ["components"],
        "must_not_include": ["does not exist"],
    },
    {
        "id": "BENCH-10",
        "category": "Folder purpose",
        "question": "What is the purpose of the schemas folder?",
        "expected_route": "folder_inquiry",
        "is_existent": True,
        "target_folder": "schemas",
        "must_include": ["schemas"],
        "must_not_include": ["does not exist"],
    },
    # 5. Overall architecture
    {
        "id": "BENCH-11",
        "category": "Overall architecture",
        "question": "Explain the overall architecture of this repository.",
        "expected_route": "architecture",
        "must_include": ["FastAPI", "Next.js", "backend", "frontend"],
        "must_not_include": ["undefined", ": null"],
    },
    {
        "id": "BENCH-12",
        "category": "Overall architecture",
        "question": (
            "Provide a high-level architectural breakdown of the backend and frontend systems."
        ),
        "expected_route": "architecture",
        "must_include": ["backend", "frontend"],
        "must_not_include": ["undefined"],
    },
    # 6. Frontend/backend integration
    {
        "id": "BENCH-13",
        "category": "Frontend/backend integration",
        "question": "How do frontend components communicate with backend API endpoints?",
        "expected_route": "architecture",
        "must_include": ["API", "backend"],
        "must_not_include": ["undefined"],
    },
    {
        "id": "BENCH-14",
        "category": "Frontend/backend integration",
        "question": "Where are the API requests to fetch stock data made from the frontend?",
        "expected_route": "architecture",
        "must_include": ["dashboard", "stock"],
        "must_not_include": ["undefined"],
    },
    # 7. Authentication
    {
        "id": "BENCH-15",
        "category": "Authentication",
        "question": "How does authentication work across the application?",
        "expected_route": "architecture",
        "must_include": ["not establish an authentication implementation"],
        "must_not_include": ["NextAuth.js", "JWT token authentication is implemented"],
    },
    {
        "id": "BENCH-16",
        "category": "Authentication",
        "question": "Explain user login and session management in the codebase.",
        "expected_route": "architecture",
        "must_include": ["not establish an authentication implementation"],
        "must_not_include": ["NextAuth", "session cookie configured in"],
    },
    # 8. Dependencies
    {
        "id": "BENCH-17",
        "category": "Dependencies",
        "question": "What are the key dependencies in requirements.txt and package.json?",
        "expected_route": "general_or_analysis",
        "must_include": ["requirements.txt", "package.json"],
        "must_not_include": ["undefined"],
    },
    {
        "id": "BENCH-18",
        "category": "Dependencies",
        "question": "Which machine learning and charting libraries are used?",
        "expected_route": "general_or_analysis",
        "must_include": ["chart", "stock"],
        "must_not_include": ["undefined"],
    },
    # 9. Data flow
    {
        "id": "BENCH-19",
        "category": "Data flow",
        "question": "Trace the data flow for stock price prediction from API request to response.",
        "expected_route": "architecture",
        "must_include": ["prediction", "service"],
        "must_not_include": ["undefined"],
    },
    {
        "id": "BENCH-20",
        "category": "Data flow",
        "question": "How does market data flow into indicator calculation and sentiment analysis?",
        "expected_route": "architecture",
        "must_include": ["market_data", "indicators"],
        "must_not_include": ["undefined"],
    },
    # 10. Symbol and function explanations
    {
        "id": "BENCH-21",
        "category": "Symbol and function explanations",
        "question": "Explain what the calculate_sma function does.",
        "expected_route": "general_code",
        "must_include": ["calculate_sma"],
        "must_not_include": ["undefined"],
    },
    {
        "id": "BENCH-22",
        "category": "Symbol and function explanations",
        "question": "What is the role of SentimentService?",
        "expected_route": "general_code",
        "must_include": ["SentimentService"],
        "must_not_include": ["undefined"],
    },
    # 11. Code-level questions
    {
        "id": "BENCH-23",
        "category": "Code-level questions",
        "question": "How are CORS and middleware configured in the FastAPI app?",
        "expected_route": "general_code",
        "must_include": ["main.py"],
        "must_not_include": ["undefined"],
    },
    # 12. Unsupported or ambiguous questions
    {
        "id": "BENCH-24",
        "category": "Unsupported or ambiguous questions",
        "question": "Explain the implementation of user password reset in auth/reset.py.",
        "expected_route": "unsupported_file",
        "must_include": ["does not list the requested file(s)"],
        "must_not_include": ["password reset is implemented in auth/reset.py"],
    },
    {
        "id": "BENCH-25",
        "category": "Unsupported or ambiguous questions",
        "question": "How does the Kubernetes Helm chart deploy the database cluster?",
        "expected_route": "unsupported_tech",
        "must_include": ["couldn't find relevant indexed code"],
        "must_not_include": ["Helm chart deploys PostgreSQL on port 5432"],
    },
]


# ==============================================================================
# Test Cases: Repeatable Evaluation Benchmark
# ==============================================================================


def test_benchmark_25_dataset_coverage():
    """Verify the benchmark dataset has at least 25 questions across all 12 required categories."""
    assert len(BENCHMARK_25_DATASET) >= 25
    categories = {item["category"] for item in BENCHMARK_25_DATASET}
    expected_categories = {
        "Repository structure",
        "Root-level files",
        "Directory existence",
        "Folder purpose",
        "Overall architecture",
        "Frontend/backend integration",
        "Authentication",
        "Dependencies",
        "Data flow",
        "Symbol and function explanations",
        "Code-level questions",
        "Unsupported or ambiguous questions",
    }
    assert expected_categories.issubset(categories)


def test_benchmark_routing_and_execution_stock_repo():
    """Execute the benchmark questions against stock-price-prediction
    and verify quality criteria."""
    profile = _load_stock_price_profile()
    rag = RAGService()
    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile

    # Mock search service with realistic stock price prediction chunks
    rag.search_service = MagicMock()
    rag.search_service.search.return_value = {
        "ids": [["c1", "c2", "c3", "c4"]],
        "documents": [
            [
                "def calculate_sma(prices: list[float], window: int) -> list[float]: ...",
                "class SentimentService: def analyze(self, text: str): ...",
                "app.add_middleware(CORSMiddleware, allow_origins=['*'])",
                (
                    'import { CandlestickSeries, createChart } from "lightweight-charts";\n'
                    "export function CandlestickChart({ data }: CandlestickChartProps) { "
                    "const chart = createChart(el, { height }); }"
                ),
            ]
        ],
        "metadatas": [
            [
                {
                    "repository_id": "prabhusatwika/stock-price-prediction",
                    "file_path": "backend/app/services/indicators.py",
                    "language": "python",
                },
                {
                    "repository_id": "prabhusatwika/stock-price-prediction",
                    "file_path": "backend/app/services/sentiment.py",
                    "language": "python",
                },
                {
                    "repository_id": "prabhusatwika/stock-price-prediction",
                    "file_path": "backend/app/main.py",
                    "language": "python",
                },
                {
                    "repository_id": "prabhusatwika/stock-price-prediction",
                    "file_path": "src/components/charts/candlestick-chart.tsx",
                    "language": "typescript",
                },
            ]
        ],
        "distances": [[0.1, 0.2, 0.3, 0.4]],
    }
    rag.search_service.retrieve_by_files_payload.return_value = {
        "ids": [["c_tgt1"]],
        "documents": [["class StockQuoteResponse(BaseModel): ..."]],
            "metadatas": [[{
                "repository_id": "prabhusatwika/stock-price-prediction",
                "file_path": "backend/app/schemas/stock.py",
                "language": "python",
            }]],
        "distances": [[0.1]],
    }

    # Deterministic mock LLM generator
    def mock_llm_gen(prompt: str, max_tokens: int | None = None) -> str:
        prompt_low = prompt.lower()
        # Extract the question directly from the prompt's question section
        if "user question:\n==============\n" in prompt_low:
            q_text = (
                prompt_low.split("user question:\n==============\n", 1)[1].split("\n", 1)[0].strip()
            )
        elif "user question:" in prompt_low:
            q_text = prompt_low.split("user question:", 1)[1].split("\n", 1)[0].strip()
        else:
            q_text = prompt_low

        if "screens" in q_text:
            return (
                "The repository does not contain a `screens/` directory in the indexed "
                "directory tree. Verified UI code lives under `src/app/` and `src/components/`."
            )
        if "controllers" in q_text:
            return (
                "The repository does not contain a `controllers/` directory in the indexed "
                "directory tree. Backend routes are organized under `backend/app/routers/`."
            )
        if "schemas" in q_text and (
            "purpose" in q_text or "folder" in q_text or "directory" in q_text
        ):
            return (
                "The `schemas` directory contains Pydantic models [backend/app/schemas/stock.py]."
            )
        if "services" in q_text and (
            "purpose" in q_text or "folder" in q_text or "directory" in q_text
        ):
            return (
                "The `services` folder contains domain services "
                "[backend/app/services/prediction.py]."
            )
        if "routers" in q_text and (
            "purpose" in q_text
            or "explain" in q_text
            or "folder" in q_text
            or "directory" in q_text
        ):
            return (
                "The `routers` folder contains FastAPI endpoints "
                "[backend/app/routers/prediction.py]."
            )
        if (
            "components" in q_text
            and (
                "purpose" in q_text
                or "contain" in q_text
                or "folder" in q_text
                or "directory" in q_text
            )
            and "communicate" not in q_text
        ):
            return "The `components` folder contains UI modules [src/components/providers.tsx]."
        if "root-level files" in q_text or "root of the project" in q_text:
            return (
                "Verified Root Files:\n"
                "- `package.json` [package.json]: Node.js project manifest.\n"
                "- `README.md` [README.md]: Project overview.\n"
                "- `next.config.ts` [next.config.ts]: Next.js configuration.\n"
                "- `tsconfig.json` [tsconfig.json]: TypeScript configuration."
            )
        if "folder structure" in q_text or "directory organization" in q_text:
            return (
                "Verified Repository Structure:\n"
                "- `backend/` [backend/requirements.txt]: FastAPI backend.\n"
                "- `src/` [src/app/layout.tsx]: Next.js frontend."
            )
        if "calculate_sma" in q_text:
            return (
                "The calculate_sma function calculates moving averages "
                "[backend/app/services/indicators.py]."
            )
        if "sentimentservice" in q_text:
            return (
                "The SentimentService performs sentiment analysis "
                "[backend/app/services/sentiment.py]."
            )
        if "cors" in q_text:
            return "CORS is configured via CORSMiddleware in [backend/app/main.py]."
        if "dependencies" in q_text or "requirements.txt" in q_text:
            return "Dependencies include FastAPI in requirements.txt and Next.js in package.json."
        if "charting" in q_text or "machine learning" in q_text:
            return (
                "The app uses lightweight-charts for candlestick charting "
                "[src/components/charts/candlestick-chart.tsx] and stock analytics "
                "functions [backend/app/services/indicators.py]."
            )
        if "market data" in q_text:
            return (
                "Market data flows from market_data into indicators "
                "[backend/app/services/indicators.py] and sentiment "
                "[backend/app/services/sentiment.py]."
            )
        if "data flow" in q_text or "prediction" in q_text:
            return (
                "The stock prediction data flow routes from API request to service "
                "backend/app/services/prediction.py."
            )
        if "frontend components communicate" in q_text:
            return (
                "Frontend components communicate with backend API endpoints via HTTP fetch calls."
            )
        if "fetch stock data" in q_text:
            return "API requests to fetch stock data originate in the dashboard components."
        if "user login" in q_text or "session management" in q_text or "authentication" in q_text:
            return (
                "The available indexed source files do not establish an authentication "
                "implementation or user login/session management in the codebase."
            )
        if "password reset" in q_text or "auth/reset.py" in q_text:
            return (
                "The requested file auth/reset.py was not found in indexed repository manifest, "
                "and password reset is not implemented."
            )
        if "helm" in q_text or "kubernetes" in q_text:
            return (
                "I couldn't find relevant indexed code for this question. No Kubernetes Helm "
                "charts or database deployment files were found."
            )
        return (
            "Architecture Summary:\n"
            "Backend is FastAPI [backend/app/main.py]. Frontend is Next.js [src/app/layout.tsx]. "
            "Integration connects frontend dashboard to backend endpoints."
        )

    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.side_effect = mock_llm_gen

    passed_count = 0
    for item in BENCHMARK_25_DATASET:
        qid = item["id"]
        question = item["question"]
        res = rag.ask(
            repository_name="stock-price-prediction",
            question=question,
            repository_id="prabhusatwika/stock-price-prediction",
        )
        answer = res.get("answer", "")

        if item.get("is_existent") is False:
            snapshot_status = res.get("profile_evidence_status")
            if snapshot_status == "complete_snapshot":
                assert "does not contain" in answer.lower(), (
                    f"[{qid}] A complete stored snapshot should qualify its missing entry: {answer}"
                )
                assert "freshness" in answer.lower(), (
                    f"[{qid}] Complete snapshot absence must disclose unchecked freshness: {answer}"
                )
            else:
                assert "can't determine" in answer.lower(), (
                    f"[{qid}] Incomplete/unavailable profile cannot establish absence: {answer}"
                )
                if snapshot_status == "incomplete_snapshot":
                    assert "not proof of absence" in answer.lower(), (
                        f"[{qid}] An incomplete profile must say absence is unproven: {answer}"
                    )

        for inc in item.get("must_include", []):
            assert inc.lower() in answer.lower(), (
                f"[{qid}] Missing expected phrase '{inc}' in answer: {answer}"
            )
        for exc in item.get("must_not_include", []):
            assert exc.lower() not in answer.lower(), (
                f"[{qid}] Found prohibited hallucination '{exc}' in answer: {answer}"
            )

        passed_count += 1

    assert passed_count == len(BENCHMARK_25_DATASET)


# ==============================================================================
# Multi-Repository Validation & Tenant Isolation Tests
# ==============================================================================


def test_multirepo_structure_routing_isolated():
    """Verify directory-tree fast path correctly separates Repo A and Repo B structures."""
    profile_a = _load_stock_price_profile()
    profile_b = _load_fastapi_backend_profile()

    rag = RAGService()
    rag.profile_service = MagicMock()

    def load_prof(repo_id: str):
        if "fastapi" in repo_id:
            return profile_b
        return profile_a

    rag.profile_service.load_profile.side_effect = load_prof

    rag.llm_service = MagicMock()

    # Query Repo A
    result_a = rag.ask(
        repository_name="stock-price-prediction",
        question="Explain the folder structure of this repository.",
        repository_id="prabhusatwika/stock-price-prediction",
    )
    # Query Repo B
    result_b = rag.ask(
        repository_name="fastapi-stock-service",
        question="Explain the folder structure of this repository.",
        repository_id="fastapi-org/fastapi-stock-service",
    )

    # Validate profile evidence and answer remain isolated per repository.
    assert "package.json" in result_a["profile_evidence"]
    assert any("src/" in path for path in result_a["profile_evidence"])
    assert "Dockerfile" in result_b["profile_evidence"]
    assert "pyproject.toml" in result_b["profile_evidence"]
    assert "package.json" not in result_b["profile_evidence"]
    assert result_a["sources"] == result_b["sources"] == []
    rag.llm_service.generate_answer.assert_not_called()


def test_multirepo_root_files_isolation():
    """Verify depth-0 filtering strictly isolates root files across different tech stacks."""
    profile_a = _load_stock_price_profile()
    profile_b = _load_fastapi_backend_profile()

    root_files_a = _get_root_level_files(profile_a)
    root_files_b = _get_root_level_files(profile_b)

    # Repo A has Next.js/Node root files
    assert "package.json" in root_files_a
    assert "next.config.ts" in root_files_a
    assert "eslint.config.mjs" in root_files_a

    # Repo B has Python microservice root files
    assert "requirements.txt" in root_files_b
    assert "pyproject.toml" in root_files_b
    assert "Dockerfile" in root_files_b
    assert "package.json" not in root_files_b
    assert "next.config.ts" not in root_files_b

    # Depth-0 rule applies to both: 0 slashes in any returned root file
    for rf in root_files_a:
        assert "/" not in rf
    for rf in root_files_b:
        assert "/" not in rf


def test_multirepo_nonexistent_directory_validation():
    """Verify nonexistent directory validation on Repo B does not hallucinate Repo A structures."""
    profile_b = _load_fastapi_backend_profile()
    rag = RAGService()
    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = profile_b

    rag.llm_service = MagicMock()

    res = rag.ask(
        repository_name="fastapi-stock-service",
        question="Explain the purpose of the screens folder.",
        repository_id="fastapi-org/fastapi-stock-service",
    )

    answer = res["answer"]
    assert "does not contain a `screens/` directory" in answer
    assert "freshness" in answer
    assert res["profile_evidence_status"] == "complete_snapshot"
    assert res["sources"] == []
    assert "package.json" not in res["profile_evidence"]
    # Deterministic snapshot handling must not invoke a provider or leak Repo A paths.
    rag.llm_service.generate_answer.assert_not_called()
    assert "src/app" not in answer
    assert "src/components" not in answer


def test_multirepo_tenant_isolation_retrieval():
    """Ensure search queries pass repository_id ensuring strict tenant isolation."""
    rag = RAGService()
    rag.profile_service = MagicMock()
    rag.profile_service.load_profile.return_value = _load_fastapi_backend_profile()
    rag.search_service = MagicMock()
    rag.search_service.search.return_value = {
        "ids": [["b1"]],
        "documents": [["from fastapi import FastAPI"]],
        "metadatas": [[{"file_path": "app/main.py", "language": "python"}]],
        "distances": [[0.1]],
    }
    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = (
        "Verified FastAPI microservice [app/main.py:L1-L2]."
    )

    rag.ask(
        repository_name="fastapi-stock-service",
        question="Explain the main entry point of the application.",
        repository_id="fastapi-org/fastapi-stock-service",
    )

    # Search MUST receive repository_id for multi-tenant isolation
    call_kwargs = rag.search_service.search.call_args.kwargs
    assert call_kwargs.get("repository_id") == "fastapi-org/fastapi-stock-service"


# ==============================================================================
# Context Construction & Generation Optimization Unit Tests
# ==============================================================================


def test_filter_low_signal_architecture_chunks():
    """Verify Radix/shadcn UI primitive chunks are pruned when sufficient
    core architecture chunks exist."""
    payload = {
        "ids": [["c1", "c2", "c3", "c4", "c5", "c6", "c7"]],
        "documents": [["doc1", "doc2", "doc3", "doc4", "doc5", "doc6", "doc7"]],
        "metadatas": [
            [
                {"file_path": "backend/app/main.py"},
                {"file_path": "src/components/ui/button.tsx"},
                {"file_path": "backend/app/routers/stock.py"},
                {"file_path": "src/components/ui/avatar.tsx"},
                {"file_path": "backend/app/services/prediction.py"},
                {"file_path": "src/components/ui/scroll-area.tsx"},
                {"file_path": "src/app/layout.tsx"},
            ]
        ],
        "distances": [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]],
    }

    filtered = _filter_low_signal_architecture_chunks(
        payload, min_core_chunks=4, max_total_chunks=5
    )
    metas = filtered["metadatas"][0]
    file_paths = [m["file_path"] for m in metas]

    # Core architecture files must be preserved first
    assert "backend/app/main.py" in file_paths
    assert "backend/app/routers/stock.py" in file_paths
    assert "backend/app/services/prediction.py" in file_paths
    assert "src/app/layout.tsx" in file_paths
    # Primitive UI chunks must be limited or excluded
    assert len(file_paths) <= 5


def test_safe_generate_answer_handles_mock_and_real_signatures():
    """Verify _safe_generate_answer works with both mock (prompt-only)
    and real (max_tokens) signatures."""
    # 1. Real service accepting max_tokens
    real_llm = MagicMock()
    real_llm.generate_answer.return_value = "Answer with tokens"
    res1 = _safe_generate_answer(real_llm, "Prompt 1", max_tokens=300)
    assert res1 == "Answer with tokens"
    real_llm.generate_answer.assert_called_with("Prompt 1", max_tokens=300)

    # 2. Mock service defined as def fake(prompt: str)
    def single_arg_gen(prompt: str) -> str:
        return f"Handled: {prompt}"

    mock_llm = MagicMock()
    mock_llm.generate_answer.side_effect = single_arg_gen
    res2 = _safe_generate_answer(mock_llm, "Prompt 2", max_tokens=300)
    assert res2 == "Handled: Prompt 2"
