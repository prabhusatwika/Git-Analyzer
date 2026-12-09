from app.services.rag.question_classifier import QuestionClassifier


def test_roadmap_intent_phrases_no_duplicates():
    roadmap_phrases = QuestionClassifier.INTENT_PHRASES["roadmap"]
    seen = set()
    duplicates = []
    for phrase in roadmap_phrases:
        norm = phrase.strip().lower()
        if norm in seen:
            duplicates.append(norm)
        seen.add(norm)

    assert duplicates == [], f"Found duplicate roadmap intent phrases: {duplicates}"
    assert len(roadmap_phrases) == len(seen)


def test_all_intent_phrases_no_duplicates():
    for intent, phrases in QuestionClassifier.INTENT_PHRASES.items():
        seen = set()
        duplicates = []
        for phrase in phrases:
            norm = phrase.strip().lower()
            if norm in seen:
                duplicates.append(norm)
            seen.add(norm)
        assert duplicates == [], f"Found duplicate phrases in intent '{intent}': {duplicates}"


def test_roadmap_intent_classification():
    qc = QuestionClassifier()
    assert qc.classify("give me a roadmap for this project") == "roadmap"
    assert qc.classify("what are the next steps") == "roadmap"
    assert qc.classify("where should i start") == "roadmap"
    assert qc.classify("suggest a roadmap") == "roadmap"


def test_question_classifier_intent_categories_reconciliation():
    expected_phrase_intents = {
        "debugging",
        "architecture",
        "disadvantages",
        "improvements",
        "roadmap",
        "parameters",
        "technology",
        "features",
        "repository",
    }
    actual_phrase_intents = set(QuestionClassifier.INTENT_PHRASES.keys())
    assert actual_phrase_intents == expected_phrase_intents
    assert len(QuestionClassifier.INTENT_PHRASES) == 9

    expected_classification_intents = expected_phrase_intents | {"file", "code"}
    assert len(expected_classification_intents) == 11


def test_repository_purpose_questions_classify_as_repository():
    qc = QuestionClassifier()
    for q in (
        "What is the main purpose of this project?",
        "What is the purpose of this repository?",
        "What is this project about?",
        "What does this application do?",
    ):
        analysis = qc.analyze(q)
        assert analysis.primary_intent == "repository", q
        assert analysis.response_intent == "repository", q
