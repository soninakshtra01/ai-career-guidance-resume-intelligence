"""
career_matcher.py
-----------------
Career recommendation, Job Description (JD) skill-gap analysis, and classical
ML baseline evaluation using TF-IDF vectorization, cosine similarity,
content-based filtering, and Scikit-learn classifiers.
"""

import json
import os
import random
from typing import Dict, List, Optional

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from nlp_pipeline import normalize_and_extract_skills, preprocess_for_matching

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CATALOG_PATH = os.path.join(BASE_DIR, "data", "career_roles_catalog.json")
EVAL_DATASET_PATH = os.path.join(BASE_DIR, "data", "evaluation_resumes.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


def load_career_catalog(catalog_path: str = CATALOG_PATH) -> List[Dict[str, object]]:
    """Load the curated catalog of career roles and skill requirements."""
    if not os.path.exists(catalog_path):
        raise FileNotFoundError(f"Career roles catalog not found at '{catalog_path}'.")
    with open(catalog_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _role_to_document(role_entry: Dict[str, object]) -> str:
    """Build a rich text representation of a career role for TF-IDF matching."""
    parts = [
        str(role_entry.get("role", "")),
        str(role_entry.get("domain", "")),
        str(role_entry.get("description", "")),
        " ".join(role_entry.get("required_skills", [])),
        " ".join(role_entry.get("preferred_skills", [])),
        " ".join(role_entry.get("education_keywords", [])),
    ]
    return preprocess_for_matching(" ".join(parts))


def recommend_careers(
    candidate_profile: Dict[str, object],
    top_k: int = 5,
    catalog_path: str = CATALOG_PATH,
) -> List[Dict[str, object]]:
    """
    Rank career paths using hybrid content-based filtering:
      - 60% TF-IDF Cosine Similarity (candidate profile vs role description/skills)
      - 40% Required/Preferred Skill Overlap Ratio
    """
    catalog = load_career_catalog(catalog_path)
    candidate_text = str(candidate_profile.get("processed_text", ""))
    if not candidate_text.strip():
        candidate_text = preprocess_for_matching(str(candidate_profile.get("raw_text", "")))

    role_docs = [_role_to_document(role) for role in catalog]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform([candidate_text] + role_docs)

    candidate_vec = tfidf_matrix[0:1]
    role_vecs = tfidf_matrix[1:]
    similarities = cosine_similarity(candidate_vec, role_vecs)[0]

    candidate_skills = set(candidate_profile.get("technical_skills", []))
    candidate_skills.update(candidate_profile.get("soft_skills", []))

    recommendations = []
    for idx, role in enumerate(catalog):
        req_skills = list(role.get("required_skills", []))
        pref_skills = list(role.get("preferred_skills", []))
        all_role_skills = set(req_skills + pref_skills)

        matched_skills = sorted(candidate_skills.intersection(all_role_skills))
        missing_required = sorted(set(req_skills) - candidate_skills)
        missing_preferred = sorted(set(pref_skills) - candidate_skills)

        req_overlap = (
            len(candidate_skills.intersection(req_skills)) / len(req_skills)
            if req_skills
            else 0.0
        )
        pref_overlap = (
            len(candidate_skills.intersection(pref_skills)) / len(pref_skills)
            if pref_skills
            else 0.0
        )
        skill_score = 0.75 * req_overlap + 0.25 * pref_overlap
        tfidf_score = float(similarities[idx])

        combined_score = (0.60 * tfidf_score) + (0.40 * skill_score)

        recommendations.append(
            {
                "role": role["role"],
                "domain": role["domain"],
                "match_score": round(combined_score * 100, 2),
                "tfidf_similarity": round(tfidf_score * 100, 2),
                "skill_overlap_score": round(skill_score * 100, 2),
                "matched_skills": matched_skills,
                "missing_required_skills": missing_required,
                "missing_preferred_skills": missing_preferred,
                "learning_path": role.get("learning_path", []),
            }
        )

    recommendations.sort(key=lambda item: item["match_score"], reverse=True)
    return recommendations[:top_k]


def load_jd_text(jd_input: str) -> str:
    """
    Accept either a .txt/.md file path or raw pasted JD text.
    Validates file existence, extension, and non-empty content when a path is given.
    """
    if not jd_input or not jd_input.strip():
        raise ValueError("Job Description input cannot be empty.")

    stripped = jd_input.strip().strip('"').strip("'")
    if stripped.lower().endswith((".txt", ".md")) or os.path.exists(stripped):
        if not os.path.exists(stripped):
            raise FileNotFoundError(f"Job Description file not found: '{stripped}'")
        if not os.path.isfile(stripped):
            raise ValueError(f"Path is not a file: '{stripped}'")
        if not stripped.lower().endswith((".txt", ".md")):
            raise ValueError("Job Description file must be '.txt' or '.md'.")
        if os.path.getsize(stripped) == 0:
            raise ValueError("The provided Job Description file is empty.")
        with open(stripped, "r", encoding="utf-8") as f:
            content = f.read().strip()
        if not content:
            raise ValueError("The Job Description file contains no readable text.")
        return content

    return stripped


def analyze_job_description(
    candidate_profile: Dict[str, object],
    jd_input: str,
) -> Dict[str, object]:
    """
    Compare a candidate's resume profile against a Job Description (JD) using
    TF-IDF cosine similarity and extracted skill overlap, returning a structured
    skill-gap report.
    """
    jd_text = load_jd_text(jd_input)
    jd_skills_info = normalize_and_extract_skills(jd_text)
    jd_skills = sorted(
        set(jd_skills_info["technical_skills"] + jd_skills_info["soft_skills"])
    )

    candidate_skills = set(candidate_profile.get("technical_skills", []))
    candidate_skills.update(candidate_profile.get("soft_skills", []))

    matching_skills = sorted(candidate_skills.intersection(jd_skills))
    missing_skills = sorted(set(jd_skills) - candidate_skills)

    candidate_processed = str(candidate_profile.get("processed_text", ""))
    jd_processed = preprocess_for_matching(jd_text)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([candidate_processed, jd_processed])
    tfidf_sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])

    skill_coverage = len(matching_skills) / len(jd_skills) if jd_skills else 0.0
    overall_match = (0.50 * tfidf_sim) + (0.50 * skill_coverage)

    return {
        "jd_skills_required": jd_skills,
        "matching_skills": matching_skills,
        "missing_skills": missing_skills,
        "tfidf_similarity_pct": round(tfidf_sim * 100, 2),
        "skill_coverage_pct": round(skill_coverage * 100, 2),
        "overall_match_pct": round(overall_match * 100, 2),
        "jd_preview": jd_text[:300] + ("..." if len(jd_text) > 300 else ""),
    }


def generate_evaluation_dataset(
    output_path: str = EVAL_DATASET_PATH,
    samples_per_role: int = 15,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a reproducible, labeled synthetic benchmark dataset of candidate
    resume texts across all roles in career_roles_catalog.json for evaluating
    TF-IDF ranking and classical ML baseline classifiers.
    """
    rng = random.Random(seed)
    catalog = load_career_catalog()
    rows = []

    project_templates = [
        "Built an end-to-end project implementing {s1} and {s2} for academic evaluation.",
        "Completed internship focused on {s1}, {s2}, and {s3} workflows.",
        "Developed capstone solution leveraging {s1}, {s2}, and {s3} with clean documentation.",
        "Collaborated in a team to deliver {s1} and {s2} modules with {edu} coursework.",
    ]

    for role_entry in catalog:
        role_name = role_entry["role"]
        req = list(role_entry["required_skills"])
        pref = list(role_entry["preferred_skills"])
        edu_kw = list(role_entry["education_keywords"])

        for i in range(samples_per_role):
            chosen_req = rng.sample(req, k=max(3, len(req) - rng.randint(0, 2)))
            chosen_pref = rng.sample(pref, k=min(len(pref), rng.randint(1, 4)))
            chosen_edu = rng.choice(edu_kw)
            skills_pool = chosen_req + chosen_pref
            rng.shuffle(skills_pool)

            s1 = skills_pool[0]
            s2 = skills_pool[min(1, len(skills_pool) - 1)]
            s3 = skills_pool[min(2, len(skills_pool) - 1)]

            proj_text = rng.choice(project_templates).format(
                s1=s1, s2=s2, s3=s3, edu=chosen_edu
            )
            resume_text = (
                f"Education: B.Tech in {chosen_edu}. "
                f"Technical Skills: {', '.join(skills_pool)}. "
                f"Projects & Experience: {proj_text} "
                f"Interests: {role_entry['domain']}."
            )
            rows.append(
                {
                    "sample_id": f"{role_name[:3].upper()}_{i+1:02d}",
                    "resume_text": resume_text,
                    "target_role": role_name,
                }
            )

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def train_and_evaluate_career_models() -> Dict[str, object]:
    """
    Evaluate:
      1. Classical ML baselines (Logistic Regression, LinearSVC, MultinomialNB)
         on TF-IDF features using a stratified 75/25 split.
      2. TF-IDF + Cosine Similarity career ranking (Top-1 Accuracy, Top-3 Recall, MRR).

    Saves model artifacts in models/ and evaluation metrics/plots in results/.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df = generate_evaluation_dataset()
    df["processed_text"] = df["resume_text"].apply(preprocess_for_matching)

    X = df["processed_text"]
    y = df["target_role"]
    roles_sorted = sorted(y.unique().tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "LinearSVC": LinearSVC(random_state=42),
        "Multinomial Naive Bayes": MultinomialNB(),
    }

    comparison_rows = []
    fitted_pipelines = {}
    summary_lines = [
        "CAREER GUIDANCE & RESUME INTELLIGENCE - MODEL EVALUATION",
        "=" * 65,
        f"Benchmark Dataset: {len(df)} labeled synthetic resumes across {len(roles_sorted)} roles",
        f"Train Split: {len(X_train)} | Unseen Test Split: {len(X_test)}",
        "",
    ]

    for name, clf in classifiers.items():
        pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
                ("clf", clf),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

        comparison_rows.append(
            {
                "Model": name,
                "Test_Accuracy": round(acc, 4),
                "Test_Precision": round(prec, 4),
                "Test_Recall": round(rec, 4),
                "Test_F1_Score": round(f1, 4),
            }
        )
        fitted_pipelines[name] = (pipe, y_pred)

        summary_lines.extend(
            [
                f"Model: {name}",
                f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}",
                classification_report(y_test, y_pred, zero_division=0),
                "-" * 65,
            ]
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        by=["Test_F1_Score", "Test_Accuracy"], ascending=False
    ).reset_index(drop=True)
    comparison_df.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"), index=False)

    best_name = str(comparison_df.loc[0, "Model"])
    best_pipe, best_pred = fitted_pipelines[best_name]

    # Save vectorizer & classifier artifacts
    joblib.dump(best_pipe.named_steps["tfidf"], os.path.join(MODELS_DIR, "career_tfidf_vectorizer.joblib"))
    joblib.dump(best_pipe, os.path.join(MODELS_DIR, "career_classifier.joblib"))

    # Confusion matrix plot for best classifier
    cm = confusion_matrix(y_test, best_pred, labels=roles_sorted)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[r[:16] for r in roles_sorted],
        yticklabels=[r[:16] for r in roles_sorted],
    )
    plt.title(f"Confusion Matrix - {best_name} (Test Set)", fontsize=13, fontweight="bold")
    plt.xlabel("Predicted Role")
    plt.ylabel("Actual Role")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    # Evaluate Content-Based TF-IDF + Cosine Similarity Ranking on unseen test split
    top1_hits = 0
    top3_hits = 0
    reciprocal_ranks = []

    for raw_proc, true_role in zip(X_test, y_test):
        skills_info = normalize_and_extract_skills(raw_proc)
        profile = {
            "processed_text": raw_proc,
            "technical_skills": skills_info["technical_skills"],
            "soft_skills": skills_info["soft_skills"],
        }
        ranked = recommend_careers(profile, top_k=10)
        ranked_roles = [r["role"] for r in ranked]
        if ranked_roles[0] == true_role:
            top1_hits += 1
        if true_role in ranked_roles[:3]:
            top3_hits += 1
        rank_pos = ranked_roles.index(true_role) + 1 if true_role in ranked_roles else 0
        reciprocal_ranks.append(1.0 / rank_pos if rank_pos > 0 else 0.0)

    n_test = len(X_test)
    ranking_metrics = {
        "Top-1 Accuracy": round(top1_hits / n_test, 4),
        "Top-3 Recall": round(top3_hits / n_test, 4),
        "MRR": round(float(np.mean(reciprocal_ranks)), 4),
    }

    # Plot ranking & classifier comparison chart
    plt.figure(figsize=(8, 4.8))
    metric_names = list(ranking_metrics.keys())
    metric_vals = list(ranking_metrics.values())
    ax = sns.barplot(x=metric_names, y=metric_vals, hue=metric_names, palette="viridis", legend=False)
    plt.ylim(0, 1.1)
    plt.title("Hybrid TF-IDF + Skill Overlap Ranking Evaluation", fontsize=12, fontweight="bold")
    plt.ylabel("Score (0 to 1)")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "ranking_evaluation.png"), dpi=150)
    plt.close()

    summary_lines.append("Hybrid TF-IDF + Skill Overlap Career Ranking Metrics (Test Set):")
    for k, v in ranking_metrics.items():
        summary_lines.append(f"  - {k}: {v:.4f}")

    with open(os.path.join(RESULTS_DIR, "evaluation_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    metadata = {
        "best_classifier": best_name,
        "classifier_comparison": comparison_rows,
        "ranking_metrics": ranking_metrics,
        "dataset_note": "Curated synthetic benchmark (150 resumes across 10 roles) for reproducible offline evaluation.",
    }
    with open(os.path.join(MODELS_DIR, "model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    meta = train_and_evaluate_career_models()
    print("Best Classifier:", meta["best_classifier"])
    print("Ranking Metrics:", meta["ranking_metrics"])
