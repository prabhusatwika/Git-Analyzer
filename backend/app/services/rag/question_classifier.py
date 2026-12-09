import re
from dataclasses import dataclass

from app.services.parser.file_parser import SUPPORTED_EXTENSIONS
from app.services.rag.file_detector import ALL_SPECIAL_FILENAMES, FileDetector


@dataclass(frozen=True)
class QuestionIntentAnalysis:
    primary_intent: str
    response_intent: str
    secondary_intents: tuple[str, ...] = ()


class QuestionClassifier:
    INTENT_PHRASES = {
        "debugging": [
            "how to fix this error",
            "fix this bug",
            "debug this issue",
            "why is this not working",
            "application is crashing",
            "runtime error",
            "error message",
            "exception occurred",
        ],
        "architecture": [
            "explain the complete architecture",
            "explain the overall architecture",
            "explain the architecture",
            "overall architecture",
            "explain overall architecture",
            "overall system architecture",
            "application architecture",
            "system architecture",
            "software architecture",
            "execution flow",
            "data flow",
            "how components interact",
            "system design",
            "backend architecture",
            "how does authentication work",
            "how does authentication work across the application",
            "authentication across the application",
            "how does auth work",
        ],
        "disadvantages": [
            "technical disadvantages",
            "what are the disadvantages",
            "limitations of this project",
            "what are the limitations",
            "project limitations",
            "identify weaknesses",
            "potential weaknesses",
            "technical limitations",
            "performance bottlenecks",
            "security vulnerabilities",
            "what are the risks",
            "what problems exist",
            "drawbacks",
        ],
        "improvements": [
            "what improvements can be made",
            "suggest improvements",
            "how can i improve",
            "how to improve",
            "ways to improve",
            "areas for improvement",
            "improve the existing code",
            "optimize the code",
            "suggest changes",
        ],
        "roadmap": [
            "implementation roadmap",
            "development roadmap",
            "step by step plan",
            "where should i start",
            "what should i do first",
            "what are the next steps",
            "how should i proceed",
            "future development plan",
            "give me a roadmap",
            "create a roadmap",
            "suggest a roadmap",
            "prepare a roadmap",
            "roadmap for this project",
        ],
        "parameters": [
            "what parameters are used",
            "parameters used for",
            "parameters used in",
            "input parameters",
            "what inputs are used",
            "features used by the model",
            "features used by the prediction model",
            "features used in the prediction model",
            "prediction model features",
            "features extracted for prediction",
            "features passed to the model",
            "features passed into the model",
            "model input features",
            "machine learning features",
            "prediction inputs",
            "model parameters",
            "hyperparameters",
            "configuration parameters",
            "function arguments",
        ],
        "technology": [
            "what technologies are used",
            "what technologies does this project use",
            "technologies used in this project",
            "what is the tech stack",
            "which technologies are used",
            "what libraries are used",
            "libraries are used",
            "what frameworks are used",
            "frameworks are used",
            "which tools are used",
            "tools are used",
            "what dependencies are used",
            "dependencies are used",
            "what backend is used",
            "which backend is used",
            "what database is used",
            "what frontend is used",
            "backend technologies",
            "frontend technologies",
            "technology stack",
            "tell me about the backend",
            "tell me about the tech stack",
        ],
        "features": [
            "what new features can i add",
            "what new features should i add",
            "which new features can be added",
            "what features should i implement",
            "suggest new features",
            "new feature suggestions",
            "recommend new features",
            "suggest features to add",
            "additional features",
            "what features are available",
            "what functionality can i add",
            "features can be added",
            "what features does this application have",
            "application features",
            "project features",
        ],
        "repository": [
            "project overview",
            "repository overview",
            "summarize this project",
            "what does this project do",
            "what does this application do",
            "purpose of this project",
            "purpose of this repository",
            "purpose of the project",
            "purpose of the repository",
            "what is this project about",
            "what is this repository about",
            "about this project",
            "about this repository",
            "explain this repository",
            "give me a project summary",
            "overall project summary",
            "explain the folder structure",
            "folder structure",
            "directory structure",
            "file structure",
            "repository layout",
            "project structure",
            "explain the directory structure",
            "explain the file structure",
            "explain the repository layout",
            "explain the repository structure",
            "repository structure",
            "codebase structure",
            "what are the important root-level files",
            "important root-level files",
            "root-level files",
            "root level files",
            "root files",
            "top-level files",
            "files at the root",
            "files in the root",
            "explain the purpose of the screens folder",
            "purpose of the folder",
            "purpose of the directory",
            "what does the folder contain",
            "what does the directory contain",
            "explain the purpose of the",
        ],
    }

    INTENT_PRIORITY = [
        "debugging",
        "architecture",
        "disadvantages",
        "improvements",
        "roadmap",
        "parameters",
        "technology",
        "features",
        "repository",
    ]

    GREETINGS = {
        "hi",
        "hii",
        "hello",
        "hey",
        "hiii",
        "good morning",
        "good afternoon",
        "good evening",
        "how are you",
        "thanks",
        "thank you",
    }

    FILE_EXTENSIONS = tuple(sorted(SUPPORTED_EXTENSIONS))
    SPECIAL_FILENAMES = tuple(sorted(ALL_SPECIAL_FILENAMES))

    def __init__(self, file_detector: FileDetector | None = None) -> None:
        self.file_detector = file_detector or FileDetector()

    @staticmethod
    def _normalize(question: str) -> str:
        question = question.lower().strip()
        question = re.sub(r"[^\w./\-\s]", " ", question)
        return re.sub(r"\s+", " ", question).strip()

    @staticmethod
    def _is_change_impact_question(q: str) -> bool:
        cues = (
            "which files would need to be modified",
            "which files need to be modified",
            "files would need to be modified",
            "files need to be modified",
            "files need to change",
            "which files must change",
            "what files should be modified",
            "what files need to be updated",
            "safest way to add",
            "how to add a new",
            "to add a new",
            "impact of changing",
        )
        return any(cue in q for cue in cues)

    @staticmethod
    def _is_yes_no_verification_question(q: str) -> bool:
        binary_starters = (
            "is ",
            "are ",
            "does ",
            "do ",
            "can ",
            "could ",
            "has ",
            "have ",
            "was ",
            "were ",
            "will ",
            "should ",
        )
        if q.startswith(binary_starters):
            return True
        binary_cues = (
            " or loaded from ",
            " or pre-trained",
            " or pretrained",
            " or stored ",
            "does it evaluate",
            "does this project implement",
            "are there ",
            "is there ",
        )
        return any(cue in q for cue in binary_cues)

    @staticmethod
    def _is_data_flow_question(q: str) -> bool:
        cues = (
            "trace the",
            "end-to-end flow",
            "end to end flow",
            "data flow",
            "execution flow",
            "transformed before",
            "before being passed",
            "originate",
            "flow from",
        )
        if any(cue in q for cue in cues):
            return True
        return "how is " in q and ("transformed" in q or "processed" in q or "passed" in q)

    @staticmethod
    def _is_debugging_question(q: str) -> bool:
        cues = (
            "why might",
            "why does",
            "why is",
            "what could cause",
            "stops working",
            "stop working",
            "which files should be inspected if",
            "what happens if",
            "request fail",
            "fails in",
            "missing chart data",
            "always returns neutral",
        )
        return any(cue in q for cue in cues)

    @staticmethod
    def _is_code_navigation_question(q: str) -> bool:
        cues = (
            "where is ",
            "which file handles",
            "which files handle",
            "which component renders",
            "which components render",
            "which router exposes",
            "which backend service",
            "which service ",
            "where are ",
        )
        return any(cue in q for cue in cues)

    @staticmethod
    def _is_ml_question(q: str) -> bool:
        cues = (
            "machine learning",
            "ml ",
            "prediction model",
            "randomforest",
            "trained",
            "confidence score",
            "model accuracy",
            "rmse",
            "r2",
            "feature",
            "prediction",
        )
        return any(cue in q for cue in cues)

    @staticmethod
    def _is_dependency_question(q: str) -> bool:
        cues = (
            "dependencies exist",
            "depend on",
            "dependency injection",
            "circular depend",
            "delegates to",
            "which modules call",
        )
        return any(cue in q for cue in cues)

    @staticmethod
    def _is_explicit_parameters_question(q: str) -> bool:
        explicit_param_cues = (
            "what parameters",
            "which parameters",
            "parameter",
            "hyperparameter",
            "input parameter",
            "function argument",
            "what inputs are used",
            "what exact features",
            "what features are passed",
            "features used by",
            "features used in",
            "features passed to",
            "features passed into",
            "features extracted for",
            "model input features",
            "target variable",
        )
        return any(cue in q for cue in explicit_param_cues)

    def _detect_specific_intent(self, question: str):
        q = self._normalize(question)

        if self._is_change_impact_question(q):
            return None

        if self._is_debugging_question(q):
            return "debugging"

        if (
            self._is_yes_no_verification_question(q)
            and not self._is_explicit_parameters_question(q)
        ):
            return None

        if self._is_data_flow_question(q):
            return None

        if self._is_explicit_parameters_question(q):
            return "parameters"

        if "limitation" in q or "limitations" in q:
            return "disadvantages"

        return None

    def _detect_response_intent(
        self, question: str, primary_intent: str
    ) -> tuple[str, tuple[str, ...]]:
        q = self._normalize(question)
        secondary: list[str] = []

        if self._is_ml_question(q):
            secondary.append("machine_learning_explanation")
        if self._is_dependency_question(q):
            secondary.append("architecture_dependency")
        if "endpoint" in q or "/api/" in q or "router" in q:
            secondary.append("api_explanation")

        if primary_intent == "conversation":
            return "conversation", ()
        if primary_intent == "debugging" or self._is_debugging_question(q):
            return "debugging", tuple(dict.fromkeys(secondary))
        if self._is_change_impact_question(q):
            return "change_impact", tuple(dict.fromkeys(secondary))
        if self._is_yes_no_verification_question(q):
            return "yes_no_verification", tuple(dict.fromkeys(secondary))
        if self._is_data_flow_question(q):
            return "data_flow_trace", tuple(dict.fromkeys(secondary))
        if primary_intent == "parameters":
            return "parameters", tuple(dict.fromkeys(secondary))
        if self._is_code_navigation_question(q):
            return "code_navigation", tuple(dict.fromkeys(secondary))
        if self._is_dependency_question(q):
            return "architecture_dependency", tuple(dict.fromkeys(secondary))
        if self._is_ml_question(q) and primary_intent in ("code", "file"):
            return "machine_learning_explanation", tuple(dict.fromkeys(secondary))
        analysis_intents = (
            "repository",
            "technology",
            "architecture",
            "disadvantages",
            "improvements",
            "roadmap",
            "features",
        )
        if primary_intent in analysis_intents:
            return primary_intent, tuple(dict.fromkeys(secondary))
        if "compare" in q or "versus" in q or " vs " in q:
            return "comparison", tuple(dict.fromkeys(secondary))
        return primary_intent, tuple(dict.fromkeys(secondary))

    def analyze(self, question: str) -> QuestionIntentAnalysis:
        primary_intent = self._classify_primary(question)
        response_intent, secondary_intents = self._detect_response_intent(question, primary_intent)
        return QuestionIntentAnalysis(
            primary_intent=primary_intent,
            response_intent=response_intent,
            secondary_intents=secondary_intents,
        )

    def classify(self, question: str) -> str:
        return self.analyze(question).primary_intent

    def _classify_primary(self, question: str) -> str:
        q = self._normalize(question)

        if not q:
            return "conversation"

        if q in self.GREETINGS:
            return "conversation"

        specific_intent = self._detect_specific_intent(q)

        if specific_intent:
            return specific_intent

        detected_files = self.file_detector.detect_all(question)

        scores = {}

        for intent, phrases in self.INTENT_PHRASES.items():
            score = 0

            for phrase in phrases:
                if phrase in q:
                    score = max(score, len(phrase.split()) * 3)

            if score:
                scores[intent] = score

        # Explicit file questions route to "file" unless broader repository/architecture
        # analysis intent was explicitly matched (or multiple files are compared for architecture).
        if detected_files:
            if scores.get("architecture") or (
                len(detected_files) > 1
                and any(
                    cue in q
                    for cue in (
                        "architecture",
                        "interact",
                        "relationship",
                        "together",
                        "flow",
                        "integrate",
                    )
                )
            ):
                return "architecture"
            if not scores:
                return "file"

        if not scores:
            return "code"

        highest_score = max(scores.values())

        for intent in self.INTENT_PRIORITY:
            if scores.get(intent) == highest_score:
                return intent

        return "code"
