from nlp_pipeline import (
    build_candidate_profile,
    clean_text,
    extract_ngrams,
    normalize_and_extract_skills,
    tokenize_and_filter,
)


def test_clean_text_preserves_tech_tokens():
    cleaned = clean_text("Built C++ & Node.js APIs; contact test@example.com https://github.com/u")
    assert "c++" in cleaned
    assert "node.js" in cleaned
    assert "test@example.com" not in cleaned
    assert "https://" not in cleaned


def test_tokenize_and_ngrams():
    tokens = tokenize_and_filter("Developed machine learning pipelines using Python and SQL.")
    assert "python" in tokens
    assert "sql" in tokens
    bigrams = extract_ngrams(tokens, n=2)
    assert "machine learning" in bigrams


def test_skill_alias_normalization():
    skills = normalize_and_extract_skills(
        "Hands-on with sklearn, tf, ReactJS, Postgres, GenAI, and teamwork."
    )
    tech = skills["technical_skills"]
    assert "scikit-learn" in tech
    assert "tensorflow" in tech
    assert "react" in tech
    assert "postgresql" in tech
    assert "llm" in tech
    assert "teamwork" in skills["soft_skills"]


def test_build_candidate_profile():
    parsed = {
        "file_name": "demo.pdf",
        "candidate_name": "Demo Student",
        "contact_summary": {"email_masked": "d***@mail.com"},
        "education": {"degrees": ["B.Tech"]},
        "certifications": ["AWS Cloud Practitioner"],
        "projects": ["NLP Resume Analyzer"],
        "experience": [],
        "interests": ["NLP"],
        "raw_text": "B.Tech student skilled in Python, NLP, NLTK, TF-IDF, and Git.",
    }
    profile = build_candidate_profile(parsed)
    assert "python" in profile["technical_skills"]
    assert "nlp" in profile["technical_skills"]
    assert len(profile["top_keywords"]) > 0
