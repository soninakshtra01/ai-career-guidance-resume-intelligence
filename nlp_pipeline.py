"""
nlp_pipeline.py
---------------
Performs NLP text cleaning, normalization, tokenization, stopword removal,
lemmatization, n-gram extraction, and canonical technical/soft skill
identification using NLTK (with safe offline fallback if corpora are absent).
"""

import re
from typing import Dict, List, Set, Tuple

import nltk
from nltk.stem import WordNetLemmatizer

# Built-in fallback English stopwords so the pipeline works offline
FALLBACK_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "he", "in", "is", "it", "its", "of", "on", "or", "that", "the",
    "to", "was", "were", "will", "with", "using", "used", "built", "developed",
    "created", "designed", "worked", "experience", "project", "projects",
}

# Canonical technical skill dictionary with common aliases
TECHNICAL_SKILL_ALIASES: Dict[str, List[str]] = {
    "python": ["python", "python3"],
    "java": ["java"],
    "c++": ["c++", "cpp"],
    "javascript": ["javascript", "js"],
    "typescript": ["typescript", "ts"],
    "sql": ["sql", "mysql", "sqlite"],
    "postgresql": ["postgresql", "postgres"],
    "mongodb": ["mongodb", "mongo"],
    "html": ["html", "html5"],
    "css": ["css", "css3"],
    "react": ["react", "reactjs", "react.js"],
    "node.js": ["node.js", "nodejs", "node js"],
    "fastapi": ["fastapi"],
    "django": ["django"],
    "flask": ["flask"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "dl"],
    "nlp": ["nlp", "natural language processing"],
    "llm": ["llm", "llms", "large language model", "large language models", "gemini", "genai", "generative ai"],
    "prompt engineering": ["prompt engineering", "prompt design"],
    "rag": ["rag", "retrieval augmented generation"],
    "tf-idf": ["tf-idf", "tfidf"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "matplotlib": ["matplotlib"],
    "seaborn": ["seaborn"],
    "pytorch": ["pytorch", "torch"],
    "tensorflow": ["tensorflow", "tf"],
    "nltk": ["nltk"],
    "spacy": ["spacy"],
    "hugging face": ["hugging face", "huggingface", "transformers"],
    "langchain": ["langchain"],
    "data visualization": ["data visualization", "visualization", "charts", "dashboards"],
    "statistics": ["statistics", "statistical analysis", "probability"],
    "power bi": ["power bi", "powerbi"],
    "tableau": ["tableau"],
    "excel": ["excel", "ms excel", "microsoft excel"],
    "etl": ["etl", "elt", "data pipeline", "data pipelines"],
    "data warehousing": ["data warehousing", "data warehouse", "snowflake", "bigquery"],
    "apache spark": ["apache spark", "pyspark", "spark"],
    "airflow": ["airflow", "apache airflow"],
    "kafka": ["kafka", "apache kafka"],
    "git": ["git", "github", "gitlab"],
    "docker": ["docker", "containers", "containerization"],
    "kubernetes": ["kubernetes", "k8s"],
    "ci/cd": ["ci/cd", "cicd", "github actions", "jenkins"],
    "aws": ["aws", "amazon web services"],
    "gcp": ["gcp", "google cloud", "google cloud platform"],
    "azure": ["azure", "microsoft azure"],
    "linux": ["linux", "ubuntu", "bash"],
    "bash": ["bash", "shell scripting"],
    "terraform": ["terraform"],
    "rest api": ["rest api", "rest apis", "restful api", "restful apis", "api"],
    "data structures": ["data structures", "algorithms", "dsa"],
    "unit testing": ["unit testing", "pytest", "unittest"],
    "networking": ["networking", "tcp/ip", "dns", "http"],
    "cybersecurity": ["cybersecurity", "information security", "infosec"],
    "vulnerability assessment": ["vulnerability assessment", "penetration testing", "pentesting"],
    "wireshark": ["wireshark"],
    "nmap": ["nmap"],
    "siem": ["siem"],
    "owasp": ["owasp"],
    "kotlin": ["kotlin"],
    "android": ["android", "jetpack compose"],
    "flutter": ["flutter", "dart"],
    "firebase": ["firebase"],
}

SOFT_SKILL_KEYWORDS: List[str] = [
    "communication",
    "teamwork",
    "leadership",
    "problem solving",
    "critical thinking",
    "time management",
    "adaptability",
    "collaboration",
    "presentation",
    "mentoring",
]


def _ensure_nltk_resources() -> Tuple[Set[str], WordNetLemmatizer]:
    """
    Safely load NLTK stopwords and WordNet lemmatizer, downloading only if
    available online and never crashing in offline environments.
    """
    for resource_path, package_name in [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
    ]:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.download(package_name, quiet=True)
            except Exception:
                pass

    try:
        from nltk.corpus import stopwords

        stop_words = set(stopwords.words("english"))
    except Exception:
        stop_words = FALLBACK_STOPWORDS

    lemmatizer = WordNetLemmatizer()
    return stop_words, lemmatizer


STOPWORDS, LEMMATIZER = _ensure_nltk_resources()


def clean_text(text: str) -> str:
    """
    Normalize raw text while preserving technical symbols (+, #, ., /, -).
    Removes emails and URLs to avoid noisy tokens.
    """
    text = text.lower()
    text = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9+#./\-\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_and_filter(text: str) -> List[str]:
    """Tokenize cleaned text and remove stopwords and single-character noise."""
    cleaned = clean_text(text)
    try:
        tokens = nltk.word_tokenize(cleaned)
    except Exception:
        tokens = re.findall(r"[a-z0-9+#./\-]+", cleaned)

    filtered = [
        tok.strip(".,-/")
        for tok in tokens
        if len(tok.strip(".,-/")) > 1 and tok.strip(".,-/") not in STOPWORDS
    ]
    return [t for t in filtered if t]


def lemmatize_tokens(tokens: List[str]) -> List[str]:
    """Lemmatize tokens using WordNet with safe fallback if corpus is unavailable."""
    lemmatized = []
    for tok in tokens:
        try:
            lemmatized.append(LEMMATIZER.lemmatize(tok))
        except Exception:
            lemmatized.append(tok)
    return lemmatized


def extract_ngrams(tokens: List[str], n: int = 2) -> List[str]:
    """Generate n-grams (e.g., bigrams) from a token list."""
    if len(tokens) < n:
        return []
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def normalize_and_extract_skills(text: str) -> Dict[str, List[str]]:
    """
    Identify and normalize technical skills and soft skills from raw text
    using boundary-aware regex matching over canonical aliases.
    """
    normalized_text = clean_text(text)
    found_technical: List[str] = []

    for canonical_skill, aliases in TECHNICAL_SKILL_ALIASES.items():
        for alias in aliases:
            escaped = re.escape(alias)
            pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
            if re.search(pattern, normalized_text):
                found_technical.append(canonical_skill)
                break

    found_soft: List[str] = []
    for soft_skill in SOFT_SKILL_KEYWORDS:
        pattern = rf"(?<![a-z0-9]){re.escape(soft_skill)}(?![a-z0-9])"
        if re.search(pattern, normalized_text):
            found_soft.append(soft_skill)

    return {
        "technical_skills": sorted(set(found_technical)),
        "soft_skills": sorted(set(found_soft)),
    }


def preprocess_for_matching(text: str) -> str:
    """Return normalized, lemmatized text string suitable for TF-IDF vectorization."""
    tokens = tokenize_and_filter(text)
    lemmas = lemmatize_tokens(tokens)
    skills = normalize_and_extract_skills(text)["technical_skills"]
    # Repeat canonical skill tokens slightly so normalized skill names carry clear signal
    combined = lemmas + skills
    return " ".join(combined)


def build_candidate_profile(parsed_resume: Dict[str, object]) -> Dict[str, object]:
    """
    Transform a parsed resume dictionary into a structured NLP profile
    containing normalized skills, n-grams, education, projects, and clean text.
    """
    raw_text = str(parsed_resume.get("raw_text", ""))
    tokens = tokenize_and_filter(raw_text)
    lemmas = lemmatize_tokens(tokens)
    bigrams = extract_ngrams(lemmas, n=2)
    skills_info = normalize_and_extract_skills(raw_text)

    # Frequency-ranked top keywords (unigrams + bigrams)
    freq: Dict[str, int] = {}
    for term in lemmas + bigrams:
        freq[term] = freq.get(term, 0) + 1
    top_keywords = [
        term for term, _ in sorted(freq.items(), key=lambda item: item[1], reverse=True)[:15]
    ]

    return {
        "file_name": parsed_resume.get("file_name", "resume.pdf"),
        "candidate_name": parsed_resume.get("candidate_name", "Candidate"),
        "contact_summary": parsed_resume.get("contact_summary", {}),
        "education": parsed_resume.get("education", {}),
        "technical_skills": skills_info["technical_skills"],
        "soft_skills": skills_info["soft_skills"],
        "certifications": parsed_resume.get("certifications", []),
        "projects": parsed_resume.get("projects", []),
        "experience": parsed_resume.get("experience", []),
        "interests": parsed_resume.get("interests", []),
        "top_keywords": top_keywords,
        "processed_text": preprocess_for_matching(raw_text),
        "raw_text": raw_text,
    }
