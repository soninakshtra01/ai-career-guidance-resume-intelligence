import pytest

from career_matcher import analyze_job_description, load_jd_text, recommend_careers
from nlp_pipeline import build_candidate_profile


def _sample_ml_profile():
    return build_candidate_profile(
        {
            "file_name": "ml_demo.pdf",
            "candidate_name": "ML Candidate",
            "contact_summary": {},
            "education": {"degrees": ["B.Tech"]},
            "certifications": [],
            "projects": ["Built ML classification models with Scikit-learn and Pandas"],
            "experience": [],
            "interests": ["Machine Learning"],
            "raw_text": (
                "B.Tech in AI/ML. Skills: Python, Machine Learning, Scikit-learn, "
                "Pandas, NumPy, SQL, Git, PyTorch, NLP."
            ),
        }
    )


def test_recommend_careers_ranks_ml_high():
    profile = _sample_ml_profile()
    recs = recommend_careers(profile, top_k=3)
    assert len(recs) == 3
    top_roles = [r["role"] for r in recs]
    assert "Machine Learning Engineer" in top_roles or "NLP / Generative AI Engineer" in top_roles
    assert 0 <= recs[0]["match_score"] <= 100


def test_analyze_jd_identifies_matching_and_missing_skills():
    profile = _sample_ml_profile()
    jd_text = (
        "Looking for an ML Engineer with Python, Scikit-learn, Pandas, SQL, "
        "Docker, FastAPI, and Kubernetes."
    )
    result = analyze_job_description(profile, jd_text)
    assert "python" in result["matching_skills"]
    assert "scikit-learn" in result["matching_skills"]
    assert "docker" in result["missing_skills"]
    assert "fastapi" in result["missing_skills"]
    assert 0 <= result["overall_match_pct"] <= 100


def test_load_jd_missing_file_raises(tmp_path):
    missing_jd = tmp_path / "missing_jd.txt"
    with pytest.raises(FileNotFoundError):
        load_jd_text(str(missing_jd))
