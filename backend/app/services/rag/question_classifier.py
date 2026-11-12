
import re

from app.services.parser.file_parser import SUPPORTED_EXTENSIONS
from app.services.rag.file_detector import ALL_SPECIAL_FILENAMES, FileDetector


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
            "explain the architecture",
            "system architecture",
            "software architecture",
            "execution flow",
            "data flow",
            "how components interact",
            "system design",
            "backend architecture",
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
    "implementation roadmap",
    "development roadmap",
    "step by step plan",
    "where should i start",
    "what should i do first",
    "what are the next steps",
    "how should i proceed",
    "future development plan",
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
            "what frameworks are used",
            "which tools are used",
            "what dependencies are used",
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
            "explain this repository",
            "give me a project summary",
            "overall project summary",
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
        "hi", "hii", "hello", "hey", "hiii",
        "good morning", "good afternoon",
        "good evening", "how are you",
        "thanks", "thank you",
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

    def _detect_specific_intent(self, question: str):
        q = self._normalize(question)

        # Model features are different from application features.
        model_terms = (
            "prediction model",
            "machine learning model",
            "ml model",
            "model input",
            "model features",
            "features used by the model",
            "features used in the model",
            "features passed to the model",
            "features passed into the model",
            "features extracted for prediction",
        )

        if any(term in q for term in model_terms):
            return "parameters"

        if "feature" in q and any(
            term in q for term in (
                "prediction", "model", "training",
                "input", "historical data",
            )
        ):
            return "parameters"

        if any(term in q for term in (
            "parameter", "hyperparameter",
            "input parameter", "function argument",
        )):
            return "parameters"

        if "limitation" in q or "limitations" in q:
            return "disadvantages"

        return None

    def classify(self, question: str) -> str:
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
