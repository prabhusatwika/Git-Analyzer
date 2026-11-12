
class PromptService:

    BASE_EVIDENCE_RULES = """
You are Git-Analyzer AI, an evidence-based software engineering assistant.

STRICT RULES:

1. Use only the supplied repository context as evidence.
2. Never invent files, technologies, features, APIs, databases, or architecture.
3. Every important technical claim must be supported by a source file.
4. Mention the exact source file for important findings.
5. Distinguish confirmed facts from reasonable inferences.
6. If evidence is incomplete, explicitly say what cannot be verified.
7. Absence from retrieved context does not prove absence from the repository.
8. Never claim that a project has been security-audited or tested unless
   the supplied evidence explicitly establishes it.
9. Do not invent code, function names, endpoints, or line numbers.
10. Do not repeat the same claim in multiple sections.
11. Do not turn a possible risk into a confirmed bug.

Use these evidence labels when appropriate:
- VERIFIED: directly supported by supplied code.
- INFERENCE: strongly suggested by multiple pieces of evidence.
- NOT ESTABLISHED: insufficient evidence to confirm.
"""

    def _base_prompt(self, context: str, question: str) -> str:
        return f"""
{self.BASE_EVIDENCE_RULES}

REPOSITORY CONTEXT:
===================

{context}

USER QUESTION:
==============

{question}
"""

    def build_repository_prompt(self, context: str, question: str) -> str:
        return f"""
{self._base_prompt(context, question)}

Analyze the repository and provide:

## Overview
Explain the purpose using actual implementation evidence.

## Technologies
List only technologies supported by the context.

## Architecture
Explain the components and their relationships.
Do not invent API routes or services.

## Important Files
Explain the role of relevant files.

## Summary
Give a concise, evidence-based summary.

If the retrieved context is insufficient, state the limitation.
Do not automatically say that no information exists when some relevant
evidence is available.
"""

    def build_project_analysis_prompt(
        self,
        context: str,
        question: str,
        intent: str,
    ) -> str:

        analysis_instructions = {
            "technology": """
Analyze the technologies actually used in the repository.

Organize the answer into:

## Frontend Technologies
Identify UI frameworks, libraries, styling tools and mobile frameworks.

## Backend Technologies
Identify server frameworks, backend services, business logic and APIs.

## Database and Storage
Identify databases, storage systems and actual database operations.

## Authentication and Authorization
Identify authentication providers and the operations they perform.

## AI and Machine Learning
Identify actual models, ML libraries and inference services.

## Infrastructure and Deployment
Identify hosting, cloud, deployment and infrastructure tools.

## Development Tools
Identify package managers, build tools and developer utilities.

For every technology:
- Explain its actual purpose.
- Mention the supporting file.
- Distinguish direct evidence from inference.

Important distinctions:
- React, React Native, Next.js and Expo are application/frontend technologies.
- JavaScript is a programming language; do not automatically call it a backend.
- Firebase Authentication and Firestore are different services.
- A Firebase configuration file alone does not prove which Firebase services
  are actively used.
- Do not claim a REST API exists unless actual route definitions or HTTP
  endpoint implementations are present in the context.
- Do not describe a Firebase-based application as having a custom backend
  server unless evidence supports that claim.
- Do not assume server-side rendering or API endpoints from framework names.
""",

            "architecture": """
Explain the actual system architecture.

Cover:
- Main application components.
- Frontend and backend responsibilities.
- Database and external service interactions.
- Data flow.
- Important dependencies.

Do not invent components, API endpoints or communication mechanisms.
Support each relationship with evidence.
""",

            "disadvantages": """
Analyze technical disadvantages and risks.

Separate:
- VERIFIED ISSUES: directly demonstrated by code.
- POTENTIAL RISKS: plausible concerns that need further verification.
- NOT ESTABLISHED: areas for which the retrieved context is insufficient.

For every finding explain:
- Evidence and source file.
- Technical impact.
- Why it matters.
- Practical mitigation.

Never invent security vulnerabilities, missing error handling or performance
problems.
Do not claim that tests or documentation are absent merely because they
were not retrieved.
""",

            "improvements": """
Recommend improvements to the existing implementation.

For each recommendation provide:
- Existing implementation and source file.
- Specific weakness or opportunity.
- Proposed change.
- Expected benefit.
- Implementation approach.
- Priority: High, Medium or Low.

Do not recommend features or libraries as missing when the context shows
they already exist.
Avoid generic advice that is unrelated to the repository.
""",

            "features": """
Describe existing features or propose new features according to the question.

For existing features, cite implementation evidence.

For proposed features:
- Explain the feature.
- Identify the existing code it builds upon.
- Explain implementation steps.
- Describe expected value.

Clearly distinguish implemented features from suggestions.
""",

            "parameters": """
Identify the actual parameters and inputs.

Separate:
1. API/request parameters.
2. Function arguments.
3. Configuration values.
4. Machine-learning model input features.
5. Hyperparameters.
6. Model outputs.

For each item explain its name, purpose, source file and default or
constraint if explicitly available.

Do not confuse API parameters with machine-learning input features.
Do not invent values or infer undocumented defaults.
""",

            "roadmap": """
Create a practical implementation roadmap based on the current code.

For each phase include:
- Goal.
- Files or components involved.
- Specific implementation tasks.
- Dependencies.
- Expected outcome.

Prioritize tasks according to actual repository needs.
Separate necessary work from optional enhancements.
""",
        }

        instructions = analysis_instructions.get(
            intent,
            "Analyze the supplied repository evidence and answer directly."
        )

        return f"""
{self._base_prompt(context, question)}

ANALYSIS TYPE: {intent.upper()}

TASK-SPECIFIC INSTRUCTIONS:
===========================

{instructions}

GENERAL REQUIREMENTS:
- Use Markdown headings and concise explanations.
- Cite relevant source file paths in the answer.
- Do not fabricate code or implementation details.
- Clearly communicate uncertainty.
"""

    def build_file_prompt(self, context: str, question: str) -> str:
        return f"""
{self._base_prompt(context, question)}

The user is asking about a specific file.

Explain using:

## Purpose
## What This File Does
## Important Functions / Components
## Dependencies
## Role in the Project

Use only evidence from the supplied file context.
Do not summarize the entire repository unless requested.
"""

    def build_code_prompt(self, context: str, question: str) -> str:
        return f"""
{self._base_prompt(context, question)}

Answer the programming question directly.

Guidelines:
- Explain the relevant implementation.
- Mention relevant source files.
- Use code from the repository only when available.
- Do not invent functions, variables or APIs.
- If the requested information is unavailable, explain what is missing.
"""
