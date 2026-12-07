"""
Architecture-Aware Query Understanding Layer.

Classifies developer questions into deterministic architectural intents
to guide targeted graph and relationship retrieval without LLM overhead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum


class ArchitectureIntent(StrEnum):
    GENERAL_CODE = "general_code"
    ARCHITECTURE_OVERVIEW = "architecture_overview"
    DEPENDENCIES = "dependencies"
    DECLARATIONS = "declarations"
    APIS = "apis"
    API_SERVICE = "api_service"
    DATABASE = "database"
    AUTH = "auth"
    EXECUTION_FLOW = "execution_flow"
    DATA_FLOW = "data_flow"
    IMPACT = "impact"
    DEBUGGING = "debugging"
    MIXED = "mixed"


@dataclass(frozen=True)
class ArchitectureQueryClassification:
    primary_intent: ArchitectureIntent
    matched_intents: tuple[ArchitectureIntent, ...] = ()
    confidence: float = 1.0
    extracted_entities: tuple[str, ...] = ()
    requires_architecture_context: bool = True
    explanation: str = ""


class ArchitectureQueryClassifier:
    """
    Deterministic rule and pattern classifier for repository architecture questions.
    """

    INTENT_PATTERNS: dict[ArchitectureIntent, list[str]] = {
        ArchitectureIntent.ARCHITECTURE_OVERVIEW: [
            r"\barchitecture\b",
            r"\b(system|software|overall|high[- ]level|project|codebase)\s+architecture\b",
            r"\bwhat\s+is\s+(the\s+)?architecture\b",
            r"\bexplain\s+(the\s+)?architecture\b",
            r"\barchitecture\s+overview\b",
            r"\bsystem\s+design\b",
            r"\bproject\s+structure\b",
            r"\b(folder|directory|file|repository)\s+structure\b",
            r"\b(repository|folder|directory)\s+layout\b",
            r"\bexplain\s+(the\s+)?(folder|directory|file|repository)\s+structure\b",
            r"\b(directory|folder)\s+tree\b",
            r"\bhow\s+is\s+(this\s+)?(project|codebase|app|system)\s+structured\b",
            r"\bcomponents?\s+(and\s+)?layers?\b",
            r"\barchitectural\s+(layers?|patterns?|topology)\b",
            r"\b(system\s+)?topology\b",
            r"\bmodule\s+breakdown\b",
            r"\b(kubernetes|k8s|helm|kafka|cassandra|cluster|event\s+bus|message\s+broker)\b",
            r"\bhigh[- ]level\s+(design|structure|overview)\b",
        ],
        ArchitectureIntent.DEPENDENCIES: [
            r"\bdependenc(y|ies)\b",
            r"\bimports?\b",
            r"\bdepend(s)?\s+on\b",
            r"\bimported\s+by\b",
            r"\bcircular\s+(dependenc(y|ies)|imports?|cycles?)\b",
            r"\bcyclic\b",
            r"\bcoupling\b",
            r"\bfan[- ]in\b",
            r"\bfan[- ]out\b",
            r"\bwhat\s+files\s+import\b",
            r"\bwho\s+calls\s+or\s+imports\b",
            r"\bstrongly\s+connected\b",
        ],
        ArchitectureIntent.DECLARATIONS: [
            r"\bclasses?\s+and\s+functions?\b",
            r"\bfunction\s+(signature|arguments?|parameters?|docstring)\b",
            r"\bclass\s+(hierarchy|definition|methods?)\b",
            r"\bwhat\s+parameters?\s+(does|do|are)\b",
            r"\bmethod\s+signature\b",
            r"\breturn\s+type\b",
            r"\btype\s+annotations?\b",
            r"\bsymbol\s+declarations?\b",
            r"\bpublic\s+(methods?|functions?)\b",
            r"\bwhere\s+is\s+(class|function|method|symbol)\b",
            r"\bfind\s+(the\s+)?declaration\b",
            r"\bexplain\s+(function|class|method)\b",
        ],
        ArchitectureIntent.APIS: [
            r"\bapi\s+(endpoints?|routes?|catalog)\b",
            r"\brest\s+(api|endpoints?|services?)\b",
            r"\bhttp\s+(methods?|requests?|endpoints?)\b",
            r"\b(get|post|put|patch|delete)\s+(request|endpoint|route)\b",
            r"\broute\s+handlers?\b",
            r"\bapi\s+discovery\b",
            r"\bwhat\s+apis?\s+(exist|are\s+exposed|are\s+defined)\b",
            r"\b(fastapi|flask|django|express|next\.?js)\s+routes?\b",
        ],
        ArchitectureIntent.API_SERVICE: [
            r"\b(which|what)\s+(backend\s+)?(service|services|handler|handlers)\b.*"
            r"\b(handles?|implements?|serves?)\b.*\b(api|route|endpoint)s?\b",
            r"\bservices?\b.{0,100}\b(used|called|invoked)\s+(for|by|from)\b"
            r".{0,100}\b(api|route|endpoint)s?\b",
            r"\broute[- ]to[- ]handler\b",
            r"\bwhere\s+(is|are)\b.{0,100}\b(api|route|endpoint)s?\b"
            r".{0,50}\b(defined|implemented|handled)\b",
            r"\b(api|route|endpoint)s?\b.{0,60}\b(implemented|handled)\s+by\b",
        ],
        ArchitectureIntent.DATABASE: [
            r"\bdatabase\s+(schema|models?|tables?|entities|migrations?)\b",
            r"\btable\s+schema\b",
            r"\bforeign\s+keys?\b",
            r"\bprimary\s+keys?\b",
            r"\bcolumns?\s+and\s+types?\b",
            r"\bcolumns?,?\s+primary\s+keys?\b",
            r"\b(sqlalchemy|prisma|django\s+orm|typeorm|drizzle)\b",
            r"\bentity[- ]relationship\b",
            r"\ber\s+diagram\b",
            r"\bmodel\s+relationships?\b",
            r"\bmigration\s+history\b",
            r"\bdatabase\s+relations?\b",
            r"\bdatabase\s+schema\b",
        ],
        ArchitectureIntent.AUTH: [
            r"\bauth(entication|orization)?\s+(flow|flows?|posture|mechanism)\b",
            r"\bhow\s+does\s+authentication\b",
            r"\bhow\s+does\s+auth(entication)?\s+work\b",
            r"\bauth(entication)?\s+across\s+(the\s+)?(app|application|system|codebase)\b",
            r"\bhow\s+is\s+auth(entication)?\s+(handled|implemented)\b",
            r"\bauthentication\s+flow\b",
            r"\blogin\s+(flow|process|api)\b",
            r"\bjwt\b",
            r"\boauth\b",
            r"\buseauth\b",
            r"\bprotected\s+routes?\b",
            r"\bguard\s+chains?\b",
            r"\bauthorization\s+guards?\b",
            r"\broles?\s+and\s+permissions?\b",
            r"\brbac\b",
            r"\btoken\s+(handling|validation|verification)\b",
            r"\bsecurity\s+(posture|diagnostics?|findings?)\b",
            r"\bunprotected\s+routes?\b",
        ],
        ArchitectureIntent.EXECUTION_FLOW: [
            r"\bexecution\s+flow\b",
            r"\bexecution\s+path\b",
            r"\btrace\s+(the\s+)?execution\b",
            r"\b(end[- ]to[- ]end|full|complete)\s+flow\b",
            r"\btrace\s+(the\s+)?(end[- ]to[- ]end\s+)?flow\b",
            r"\bwhat\s+happens\s+when\s+(a\s+)?(user|client|request)\b",
            r"\bwhat\s+happens\s+in\s+(the\s+)?(backend\s+and\s+frontend|frontend\s+and\s+backend)\b",
            r"\bhow\s+does\s+(the\s+)?(frontend|ui|client)\s+(communicate|talk|connect|interact)\s+with\s+(the\s+)?(?:\w+\s+)?(backend|api|server)\b",
            r"\bwhich\s+(api\s+)?endpoints?\s+are\s+(actually\s+)?called\s+by\s+(the\s+)?(ui|frontend|client)\b",
            r"\bfollow\s+(the\s+)?request\s+from\s+(the\s+)?(ui|frontend|client)\b",
            r"\bwhich\s+(components?|files?|routes?|endpoints?)\s+(call|invoke|use)\s+(this|the)\s+service\b",
            r"\bentry\s+points?\b",
            r"\bcall\s+graph\b",
            r"\bcall\s+chain\b",
            r"\bfunction\s+calls?\b",
            r"\bhow\s+does\s+execution\s+(start|flow|work)\b",
            r"\bcaller\s+and\s+callee\b",
            r"\bcallers?\b",
            r"\bcallees?\b",
            r"\bwho\s+calls\b",
            r"\bruntime\s+flow\b",
        ],
        ArchitectureIntent.DATA_FLOW: [
            r"\bdata\s+flow\b",
            r"\bsource[- ]to[- ]sink\b",
            r"\bwhere\s+does\s+(the\s+)?data\s+(go|flow|originate)\b",
            r"\bsensitive\s+data\s+(flow|flows?)\b",
            r"\bdata\s+pipeline\b",
            r"\binput\s+to\s+database\b",
            r"\bdata\s+trace\b",
            r"\b(flow|travels?|moves?)\s+from\s+.*to\s+database\b",
            r"\bhow\s+(does\s+)?data\s+(travels?|moves?|flows?)\b",
            r"\b(logged|leaked|exposed)\b",
            r"\btrace\s+how\s+.*flows\b",
        ],
        ArchitectureIntent.IMPACT: [
            r"\bblast\s+radius\b",
            r"\bimpact\s+analysis\b",
            r"\bwhat\s+(files?|functions?|components?)\s+are\s+affected\s+if\b",
            r"\bif\s+i\s+(change|modify|edit|update|delete)\b",
            r"\btransitive\s+impact\b",
            r"\bdependent\s+files\s+if\b",
            r"\bbreaking\s+changes?\s+impact\b",
            r"\bwho\s+will\s+break\s+if\b",
            r"\bwhat\s+breaks\s+if\b",
            r"\bwhat\s+(files?|components?|.*)?\s*(will|might)\s+break\s+if\b",
            r"\bimpact\s+of\s+(changing|modifying|updating)\b",
        ],
        ArchitectureIntent.DEBUGGING: [
            r"\bhow\s+to\s+fix\s+(this\s+)?(bug|error|issue)\b",
            r"\bhow\s+can\s+i\s+fix\b",
            r"\bwhy\s+is\s+(this|it)\s+(failing|crashing|not\s+working)\b",
            r"\bwhy\s+is\s+.*returning\s+4\d\d\b",
            r"\bconnection\s+pool\s+timeout\b",
            r"\bruntime\s+error\b",
            r"\btraceback\b",
            r"\bexception\s+occurred\b",
            r"\bdebug\s+(this\s+)?(issue|bug|problem)\b",
            r"\bfix\s+this\s+crash\b",
        ],
        ArchitectureIntent.MIXED: [
            r"\b(pipeline|workflow)\s+connects?\b",
            r"\bconnects?\s+.*and\b",
            r"\binteractions?\s+between\b",
            r"\bhow\s+do\s+.*and\s+.*interact\b",
            r"\bhow\s+does\s+.*impact\s+.*and\b",
            r"\binter[- ]component\b",
        ],
    }

    def __init__(self) -> None:
        self._compiled_patterns = {
            intent: [re.compile(p, re.IGNORECASE) for p in patterns]
            for intent, patterns in self.INTENT_PATTERNS.items()
        }

    def _extract_potential_entities(self, question: str) -> list[str]:
        entities: list[str] = []
        # Match file extensions
        for match in re.finditer(
            r"\b[\w\-./]+\.(py|ts|tsx|js|jsx|json|sql|md)\b", question, re.IGNORECASE
        ):
            entities.append(match.group(0))
        # Match route endpoints
        for match in re.finditer(r"(/[a-zA-Z0-9_\-{}]+){2,}", question):
            entities.append(match.group(0))
        # Match camelCase or PascalCase classes / identifiers
        for match in re.finditer(r"\b[A-Z][a-zA-Z0-9_]{2,}\b", question):
            entities.append(match.group(0))
        # Match function calls like foo()
        for match in re.finditer(r"\b([a-z_][a-z0-9_]+)\(\)", question, re.IGNORECASE):
            entities.append(match.group(1))

        return list(dict.fromkeys(entities))

    def classify(self, question: str) -> ArchitectureQueryClassification:
        q = question.strip()
        if not q:
            return ArchitectureQueryClassification(
                primary_intent=ArchitectureIntent.GENERAL_CODE,
                confidence=1.0,
                requires_architecture_context=False,
                explanation="Empty question defaults to general code retrieval.",
            )

        matched_intents: list[ArchitectureIntent] = []
        entities = self._extract_potential_entities(q)

        for intent, regexes in self._compiled_patterns.items():
            for r in regexes:
                if r.search(q):
                    if intent not in matched_intents:
                        matched_intents.append(intent)
                    break

        # Endpoint-to-service questions should use API discovery and direct call
        # evidence. Import dependencies are not sufficient to answer this question.
        if ArchitectureIntent.API_SERVICE in matched_intents:
            matched_intents = [
                intent
                for intent in matched_intents
                if intent != ArchitectureIntent.DEPENDENCIES
            ]

        if not matched_intents:
            # Check if entities suggest an architectural category
            if any(e.startswith("/") for e in entities):
                matched_intents.append(ArchitectureIntent.APIS)
            elif any(e.endswith((".py", ".ts", ".tsx", ".js")) for e in entities) and (
                "affect" in q.lower() or "impact" in q.lower()
            ):
                matched_intents.append(ArchitectureIntent.IMPACT)

        if not matched_intents:
            return ArchitectureQueryClassification(
                primary_intent=ArchitectureIntent.GENERAL_CODE,
                matched_intents=(),
                confidence=0.9,
                extracted_entities=tuple(entities),
                requires_architecture_context=False,
                explanation=(
                    "No specific architectural intent matched; "
                    "proceeding with standard code RAG."
                ),
            )

        if len(matched_intents) > 1:
            primary = ArchitectureIntent.MIXED
            explanation = (
                f"Multi-domain architectural query matching: "
                f"{', '.join(i.value for i in matched_intents)}."
            )
        else:
            primary = matched_intents[0]
            explanation = f"Classified as {primary.value}."

        return ArchitectureQueryClassification(
            primary_intent=primary,
            matched_intents=tuple(matched_intents),
            confidence=0.95,
            extracted_entities=tuple(entities),
            requires_architecture_context=True,
            explanation=explanation,
        )
