# AI-Powered Career Guidance and Resume Intelligence System

A modular, command-line-only Python application that parses PDF resumes, normalizes technical and soft skills using NLP, recommends career paths via **TF-IDF + Cosine Similarity + Content-Based Filtering**, performs **Job Description (JD) skill-gap analysis**, and integrates **Google Gemini (`google-genai`)** for grounded resume feedback and interactive career advising.

---

## 1. Problem Statement

Students and job seekers frequently submit generic resumes without knowing which roles best fit their current skills, which specific skills are missing for a target job description, or how to present existing projects clearly. Manual resume review is slow and inconsistent. This CLI system automates resume intelligence, role matching, skill-gap detection, and personalized career guidance in a single terminal workflow.

---

## 2. Project Objectives

- Parse and validate PDF resumes safely using **PyMuPDF (`pymupdf`)** while masking sensitive PII (`email`, `phone`) in logs and outputs.
- Build an offline-resilient **NLTK** NLP pipeline for text cleaning, tokenization, stopword removal, lemmatization, n-gram extraction, and canonical skill normalization.
- Rank career paths from a curated 10-role catalog using **TF-IDF vectorization**, **cosine similarity**, and **skill-overlap filtering**.
- Analyze Job Descriptions (`.txt`/`.md` or pasted text) to compute match scores and list **matching skills** vs **missing skill gaps**.
- Integrate **Google Gemini** (`gemini-2.5-flash` via `google-genai` and `.env`) with grounded prompts, multi-turn CLI chatbot support, and graceful offline/quota fallback.
- Evaluate classical ML & ranking baselines reproducibly and generate a 12-section academic PDF report (`report/Project_Report.pdf`).

---

## 3. Key Features

- **Strict PDF Validation & PII Masking:** Rejects missing, non-`.pdf`, 0-byte, corrupt, encrypted, or scanned/empty PDFs; masks emails and phone numbers before display/logging.
- **Canonical Skill Normalization:** Maps aliases like `sklearn` -> `scikit-learn`, `tf` -> `tensorflow`, `reactjs` -> `react`, `postgres` -> `postgresql`, and `genai` -> `llm`.
- **Hybrid Career Matcher:** Combines 60% TF-IDF Cosine Similarity + 40% Required/Preferred Skill Overlap.
- **JD Skill-Gap Analyzer:** Compares resume skills against any JD and highlights missing skills.
- **Grounded GenAI Career Assistant & Chatbot:** Suggests improvements, rewrites project bullets truthfully, writes tailored summaries, builds 4-week roadmaps, and answers multi-turn questions—with automatic offline fallback if `GEMINI_API_KEY` is not set or quota is exceeded.

---

## 4. Technologies Used

- **Python 3.10+**
- **PyMuPDF (`pymupdf`)** — PDF validation and text extraction
- **NLTK** — tokenization, stopword removal, WordNet lemmatization (with offline fallback)
- **Scikit-learn, Pandas, NumPy, Joblib** — TF-IDF vectorization, cosine similarity, Logistic Regression, LinearSVC, MultinomialNB, evaluation & artifact persistence
- **Matplotlib & Seaborn** — confusion matrix and ranking evaluation plots
- **Google GenAI SDK (`google-genai`) & `python-dotenv`** — Gemini API integration via `.env`
- **FPDF2** — automated 12-section PDF project report generation
- **Pytest** — 17 unit & integration tests

---

## 5. Dataset & Sample Data Details (Transparency & Licensing)

- **`data/career_roles_catalog.json`:** Original curated catalog of 10 realistic technology career paths (Machine Learning Engineer, Data Scientist, Data Analyst, NLP/GenAI Engineer, Backend Software Engineer, Full Stack Developer, Cloud & DevOps Engineer, Cybersecurity Analyst, Data Engineer, Android/Mobile Developer) with required/preferred skills and learning paths.
- **`data/sample_resumes/` & `data/sample_jds/`:** Original synthetic sample PDF resumes and sample Job Descriptions created specifically for testing and demonstration (free of real personal data).
- **`data/evaluation_resumes.csv`:** Synthetic labeled benchmark dataset (150 resumes across 10 roles, 75/25 stratified split) generated reproducibly by `career_matcher.py` for offline baseline evaluation. *Limitation:* Controlled synthetic data exhibits clean role separation, so benchmark scores reflect catalog separability rather than noisy real-world HR data.

---

## 6. Project Structure

```text
Career_Guidance_Resume_Intelligence/
├── main.py                      # Interactive CLI menu & argparse entry point
├── resume_parser.py             # PyMuPDF validation, text extraction, PII masking & section parsing
├── nlp_pipeline.py              # NLTK preprocessing, n-grams & canonical skill normalization
├── career_matcher.py            # TF-IDF + cosine similarity ranking, JD skill-gap & ML evaluation
├── genai_assistant.py           # Google Gemini integration, grounded prompts, fallback & CLI chatbot
├── report_generator.py          # Generates 12-section report/Project_Report.pdf
├── data/
│   ├── career_roles_catalog.json
│   ├── evaluation_resumes.csv
│   ├── sample_jds/
│   └── sample_resumes/
├── models/                      # Saved TF-IDF vectorizer, classifier & metadata
├── results/                     # Evaluation CSV, summary, plots & GenAI sample logs
├── tests/                       # Pytest unit & integration tests (17 tests)
├── report/Project_Report.pdf    # Generated academic project report
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## 7. Installation & Configuration

```bash
# 1. Navigate to the project directory
cd Career_Guidance_Resume_Intelligence

# 2. Create and activate a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Configure Google Gemini API key
copy .env.example .env
# Edit .env and set GEMINI_API_KEY=your_actual_key
```

*(Note: Never commit `.env` to Git. It is already listed in `.gitignore`.)*

---

## 8. Execution Commands

```bash
# Run interactive menu-driven CLI
python main.py

# Direct CLI mode: parse resume, rank careers, and analyze JD
python main.py --resume data/sample_resumes/sample_ai_ml_resume.pdf --jd data/sample_jds/ml_engineer_jd.txt

# Run ML & ranking baseline evaluation (saves models/ and results/)
python main.py --evaluate

# Generate/update the 12-section PDF project report
python report_generator.py

# Run all 17 unit & integration tests
pytest -v
```

---

## 9. Sample Terminal Output

```text
=================================================================
EXTRACTED RESUME PROFILE
=================================================================
File              : sample_ai_ml_resume.pdf
Candidate         : Ananya Verma
Masked Email      : a**********a@example.com
Masked Phone      : **********44
Degrees           : B.Tech
Technical Skills  : git, machine learning, matplotlib, nlp, nltk, numpy, pandas, python, scikit-learn, seaborn, sql, tensorflow, tf-idf
Soft Skills       : communication, problem solving, teamwork

=================================================================
TOP CAREER RECOMMENDATIONS (TF-IDF + SKILL OVERLAP)
=================================================================
1. Machine Learning Engineer (Artificial Intelligence & Machine Learning)
   Overall Match: 54.26% | TF-IDF Sim: 35.67% | Skill Overlap: 82.14%
   Matched Skills         : git, machine learning, nlp, numpy, pandas, python, scikit-learn, sql, tensorflow
   Missing Required Skills: None

=================================================================
JOB DESCRIPTION (JD) SKILL-GAP REPORT
=================================================================
Overall JD Match    : 52.45%
TF-IDF Similarity   : 33.47%
Skill Coverage      : 71.43%
Matching Skills     : git, machine learning, nlp, nltk, numpy, pandas, python, scikit-learn, sql, tensorflow
Missing Skill Gaps  : docker, fastapi, pytorch, spacy
```

---

## 10. Sample GenAI Prompt & Grounded Response

**Prompt Structure (sent to Gemini or offline fallback):**
- **System Instruction:** Ground every suggestion strictly in the extracted resume profile and JD data; never fabricate degrees, companies, or metrics.
- **User Prompt:** Includes Candidate Label, Degrees, Technical/Soft Skills, Projects, Experience, Top Career Matches, and JD Skill Gaps, followed by the specific task (e.g., 5 resume improvements or 4-week roadmap).
- Sample prompt/response logs are automatically recorded in `results/genai_sample_logs.json`.

---

## 11. Model & Ranking Evaluation Results

Evaluated on the curated synthetic benchmark (`150` resumes across `10` roles; `112` train / `38` unseen test split):

| Classifier (TF-IDF Features) | Test Accuracy | Test Precision | Test Recall | Test F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| LinearSVC | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Multinomial Naive Bayes | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

**Hybrid TF-IDF + Skill Overlap Ranking (Unseen Test Split):**
- **Top-1 Accuracy:** `1.0000` | **Top-3 Recall:** `1.0000` | **MRR:** `1.0000`

*(As noted in Section 5, these scores reflect clean separability on our synthetic role-based benchmark; real-world resumes with overlapping or ambiguous phrasing will produce lower, more varied scores.)*

---

## 12. Terminal Screenshots (For Academic Submission)

Before submitting, capture and attach screenshots of the following terminal runs in your submission appendix/slides:
1. `[Screenshot 1]` `python main.py --resume data/sample_resumes/sample_ai_ml_resume.pdf --jd data/sample_jds/ml_engineer_jd.txt`
2. `[Screenshot 2]` Interactive GenAI Assistant & Multi-turn CLI Career Chatbot (`python main.py`, Options 4 & 5)
3. `[Screenshot 3]` `pytest -v` showing all 17 tests passing
