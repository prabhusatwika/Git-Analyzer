"""
Pure, deterministic conversation-context utilities for multi-turn RAG.

Step 2 provides standalone follow-up detection, strict history bounding, and
deterministic query rewriting without wiring into retrieval or prompt services.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

MAX_RECENT_USER_TURNS = 3
MAX_RECENT_ASSISTANT_TURNS = 1
MAX_USER_TURN_CHARS = 300
MAX_ASSISTANT_TURN_CHARS = 400
MAX_CONVERSATION_HINT_CHARS = 1200

_GREETING_ONLY_RE = re.compile(
    r"^(?:(?:hi+|hello|hey+)(?:\s+there)?|good\s+(?:morning|afternoon|evening)|"
    r"thanks(?:\s+a\s+lot)?|thank\s+you(?:\s+very\s+much)?|"
    r"ok(?:ay)?|got\s+it|sounds\s+good|bye|goodbye)[!.,\s]*$",
    re.IGNORECASE,
)

# Self-contained repository-level demonstratives (e.g., "this project", "this repo")
_REPO_SELF_CONTAINED_THIS_RE = re.compile(
    r"\b(?:this|the)\s+(?:project|repository|repo|codebase|app|application|system)\b",
    re.IGNORECASE,
)

# Anaphoric pronouns / demonstratives referring to prior conversation context
_FOLLOW_UP_PRONOUN_RE = re.compile(
    r"\b(?:it|its|they|them|their|theirs)\b|"
    r"\b(?:this|that|these|those)\s+(?:file|function|method|class|module|endpoint|"
    r"route|router|service|component|schema|model|error|issue|bug|logic|flow|one|ones)\b|"
    r"\b(?:explain|describe|clarify|elaborate\s+on)\s+(?:this|that)\b|"
    r"\bwhat\s+does\s+(?:this|that)\s+(?:do|mean|return|handle)\b|"
    r"\bwhy\s+(?:does|is)\s+(?:this|that)\b",
    re.IGNORECASE,
)

_ELLIPTICAL_FOLLOW_UP_RE = re.compile(
    r"^(?:what|how)\s+about\b|"
    r"^(?:and|also)\b|"
    r"^(?:tell\s+me\s+more|explain\s+(?:more|further)|elaborate|go\s+deeper|"
    r"more\s+details|what\s+else|anything\s+else|continue|same\s+for)\b|"
    r"\b(?:the\s+(?:same|previous|above|earlier)\s+"
    r"(?:file|function|method|class|endpoint|service|module|one)|"
    r"previous\s+(?:answer|response|question))\b",
    re.IGNORECASE,
)

_MEANINGFUL_TOKEN_RE = re.compile(r"[A-Za-z0-9_./\-]{2,}")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "what", "which",
        "where", "when", "how", "why", "does", "do", "is", "are", "was", "were",
        "can", "could", "would", "should", "about", "into", "tell", "me", "explain",
        "please", "give", "show", "more", "further", "help", "hi", "hello", "hey",
        "there", "here", "thanks", "thank", "you", "it", "its", "they", "them", "their",
    }
)


@dataclass(frozen=True)
class BoundedTurn:
    role: str  # "user" | "assistant"
    content: str


@dataclass(frozen=True)
class BoundedConversationContext:
    turns: tuple[BoundedTurn, ...]
    hint_block: str
    user_turn_count: int
    assistant_turn_count: int


@dataclass(frozen=True)
class FollowUpRewriteResult:
    original_question: str
    standalone_question: str
    is_follow_up: bool
    rewritten: bool
    bounded_history: BoundedConversationContext


def _truncate_text(text: str, max_chars: int) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if max_chars <= 0:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[:max_chars]
    return cleaned[: max_chars - 3].rstrip() + "..."


def _extract_role_and_content(raw_turn: Any) -> tuple[str, str] | None:
    if isinstance(raw_turn, Mapping):
        role_raw = raw_turn.get("role")
        content_raw = raw_turn.get("content")
    else:
        role_raw = getattr(raw_turn, "role", None)
        content_raw = getattr(raw_turn, "content", None)

    if not isinstance(role_raw, str) or not isinstance(content_raw, str):
        return None
    role = role_raw.strip().lower()
    if role not in {"user", "assistant"}:
        return None
    content = re.sub(r"\s+", " ", content_raw).strip()
    if not content:
        return None
    return role, content


_INTRA_SENTENCE_ANTECEDENT_RE = re.compile(
    r"(?i:^(?:when|if|whenever|once|after|before|while|unless)\b[^,\n]{3,},|"
    r"\b(?:a|an|each|every|any)\s+[a-z][a-z0-9_-]{2,}\b|"
    r"\b[\w./-]+\.(?:py|tsx?|jsx?|json|ya?ml|toml|md|sql)\b)|"
    r"`[^`]+`|"
    r"\b[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+\b|"
    r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b|"
    r"\b[A-Za-z_][A-Za-z0-9_]*\(\)"
)


_GENERIC_PRONOUN_ONLY_RE = re.compile(
    r"^(?:it|its|they|them|their|theirs)$",
    re.IGNORECASE,
)
_EXPLICIT_CODE_ENTITY_RE = re.compile(
    r"`[^`]+`|"
    r"(?i:\b[\w./-]+\.(?:py|tsx?|jsx?|json|ya?ml|toml|md|sql)\b)|"
    r"\b[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+\b|"
    r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b|"
    r"\b[A-Za-z_][A-Za-z0-9_]*\(\)"
)
_INTRO_CLAUSE_PREFIX_RE = re.compile(
    r"^(?:when|if|whenever|once|after|before|while|unless)\b[^,\n]*$",
    re.IGNORECASE,
)


def is_follow_up_question(question: str) -> bool:
    """
    Deterministically detect whether `question` is an incomplete or contextual
    follow-up referencing earlier turns, while keeping greetings and
    self-contained repository questions False.
    """
    q = (question or "").strip()
    if not q:
        return False
    if _GREETING_ONLY_RE.match(q):
        return False

    if _ELLIPTICAL_FOLLOW_UP_RE.search(q):
        return True

    # Remove self-contained "this project/repository/codebase" phrases before
    # inspecting all pronoun/demonstrative matches.
    q_without_repo_this = _REPO_SELF_CONTAINED_THIS_RE.sub(" ", q)
    for match in _FOLLOW_UP_PRONOUN_RE.finditer(q_without_repo_this):
        matched_text = match.group(0).strip()
        prefix = q_without_repo_this[: match.start()]
        suffix = q_without_repo_this[match.end() :]
        if _GENERIC_PRONOUN_ONLY_RE.match(matched_text):
            if not _INTRA_SENTENCE_ANTECEDENT_RE.search(prefix):
                return True
            continue

        if _EXPLICIT_CODE_ENTITY_RE.search(prefix):
            continue
        if (
            matched_text.lower().startswith("this ")
            and _INTRO_CLAUSE_PREFIX_RE.match(prefix)
            and "," in suffix
        ):
            continue
        return True

    return False


def _fit_turns_to_hint_block(
    turns: Sequence[BoundedTurn],
    *,
    max_chars: int = MAX_CONVERSATION_HINT_CHARS,
) -> tuple[tuple[BoundedTurn, ...], str]:
    """
    Format bounded turns into a compact hint block capped at `max_chars`,
    explicitly tracking which turns survived without substring matching.
    """
    if not turns or max_chars <= 0:
        return (), ""

    retained = list(turns)
    lines = [
        f"- {'Previous User Question' if t.role == 'user' else 'Previous Assistant Note'}: {t.content}"
        for t in retained
    ]

    while len(retained) > 1 and len("\n".join(lines)) > max_chars:
        retained.pop(0)
        lines.pop(0)

    block = "\n".join(lines)
    if len(block) > max_chars and retained:
        only = retained[0]
        prefix = f"- {'Previous User Question' if only.role == 'user' else 'Previous Assistant Note'}: "
        avail = max(0, max_chars - len(prefix))
        if avail == 0:
            return (), ""
        truncated_content = _truncate_text(only.content, avail)
        retained = [BoundedTurn(role=only.role, content=truncated_content)]
        block = f"{prefix}{truncated_content}"

    return tuple(retained), block


def format_conversation_hints(
    turns: Sequence[BoundedTurn],
    *,
    max_chars: int = MAX_CONVERSATION_HINT_CHARS,
) -> str:
    """
    Format bounded turns into a compact hint block capped at `max_chars`.
    """
    _, block = _fit_turns_to_hint_block(turns, max_chars=max_chars)
    return block


def bound_conversation_history(
    history: Sequence[Any] | None,
    *,
    max_user_turns: int = MAX_RECENT_USER_TURNS,
    max_assistant_turns: int = MAX_RECENT_ASSISTANT_TURNS,
    max_user_chars: int = MAX_USER_TURN_CHARS,
    max_assistant_chars: int = MAX_ASSISTANT_TURN_CHARS,
    max_hint_chars: int = MAX_CONVERSATION_HINT_CHARS,
) -> BoundedConversationContext:
    """
    Validate, sanitize, and bound conversation history to at most `max_user_turns`
    recent user questions and `max_assistant_turns` recent assistant answer,
    preserving chronological order and capping total hint size.
    """
    if not history:
        return BoundedConversationContext(
            turns=(),
            hint_block="",
            user_turn_count=0,
            assistant_turn_count=0,
        )

    valid_turns: list[tuple[int, BoundedTurn]] = []
    for idx, raw in enumerate(history):
        parsed = _extract_role_and_content(raw)
        if parsed is None:
            continue
        role, content = parsed
        limit = max_user_chars if role == "user" else max_assistant_chars
        bounded_content = _truncate_text(content, limit)
        if bounded_content:
            valid_turns.append((idx, BoundedTurn(role=role, content=bounded_content)))

    if not valid_turns:
        return BoundedConversationContext(
            turns=(),
            hint_block="",
            user_turn_count=0,
            assistant_turn_count=0,
        )

    selected_indices: set[int] = set()
    user_kept = 0
    assistant_kept = 0

    for idx, turn in reversed(valid_turns):
        if turn.role == "user" and user_kept < max(0, max_user_turns):
            selected_indices.add(idx)
            user_kept += 1
        elif turn.role == "assistant" and assistant_kept < max(0, max_assistant_turns):
            selected_indices.add(idx)
            assistant_kept += 1
        if user_kept >= max_user_turns and assistant_kept >= max_assistant_turns:
            break

    chronological = [turn for idx, turn in valid_turns if idx in selected_indices]
    final_turns, hint_block = _fit_turns_to_hint_block(chronological, max_chars=max_hint_chars)

    return BoundedConversationContext(
        turns=final_turns,
        hint_block=hint_block,
        user_turn_count=sum(1 for t in final_turns if t.role == "user"),
        assistant_turn_count=sum(1 for t in final_turns if t.role == "assistant"),
    )


def _has_meaningful_topic(text: str) -> bool:
    tokens = [
        tok.lower()
        for tok in _MEANINGFUL_TOKEN_RE.findall(text or "")
        if tok.lower() not in _STOPWORDS
    ]
    return len(tokens) >= 1


def rewrite_follow_up_question(
    question: str,
    history: Sequence[Any] | None = None,
) -> FollowUpRewriteResult:
    """
    Deterministically rewrite an incomplete follow-up question into a
    standalone retrieval query using bounded prior user turns (and assistant
    context only as a fallback hint). Never invents filenames or symbols.
    """
    raw_q = (question or "").strip()
    bounded = bound_conversation_history(history)

    if not raw_q or not is_follow_up_question(raw_q):
        return FollowUpRewriteResult(
            original_question=question,
            standalone_question=question,
            is_follow_up=False,
            rewritten=False,
            bounded_history=bounded,
        )

    user_turns = [t for t in bounded.turns if t.role == "user"]
    assistant_turns = [t for t in bounded.turns if t.role == "assistant"]

    # Prefer the most recent standalone (non-follow-up) meaningful user turn so
    # chained follow-ups preserve the earlier standalone topic. Fall back to the
    # most recent meaningful user turn, and finally to a bounded assistant note.
    anchor_turn: BoundedTurn | None = None
    for turn in reversed(user_turns):
        if (
            not is_follow_up_question(turn.content)
            and _has_meaningful_topic(turn.content)
            and not _GREETING_ONLY_RE.match(turn.content)
        ):
            anchor_turn = turn
            break

    if anchor_turn is None:
        for turn in reversed(user_turns):
            if _has_meaningful_topic(turn.content) and not _GREETING_ONLY_RE.match(turn.content):
                anchor_turn = turn
                break

    if anchor_turn is None:
        for turn in reversed(assistant_turns):
            if _has_meaningful_topic(turn.content) and not _GREETING_ONLY_RE.match(turn.content):
                anchor_turn = turn
                break

    if anchor_turn is None:
        return FollowUpRewriteResult(
            original_question=question,
            standalone_question=question,
            is_follow_up=True,
            rewritten=False,
            bounded_history=bounded,
        )

    topic_summary = _truncate_text(anchor_turn.content.rstrip("?.! "), 180)
    standalone = f"{raw_q} (Context: {topic_summary})"
    return FollowUpRewriteResult(
        original_question=question,
        standalone_question=standalone,
        is_follow_up=True,
        rewritten=True,
        bounded_history=bounded,
    )
