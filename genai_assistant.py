"""
genai_assistant.py
------------------
Integrates Google Gemini (via the official google-genai SDK) using environment
variables loaded from .env. Provides grounded resume improvement suggestions,
bullet-point rewriting, tailored summaries, personalized learning roadmaps,
and an interactive multi-turn CLI Career Chatbot with graceful offline/quota fallback.
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Optional

from dotenv import load_dotenv

from career_matcher import BASE_DIR, RESULTS_DIR

# Load environment variables from .env if present (never hardcode API keys)
load_dotenv(os.path.join(BASE_DIR, ".env"))

DEFAULT_MODEL = "gemini-2.5-flash"
GENAI_LOG_PATH = os.path.join(RESULTS_DIR, "genai_sample_logs.json")

SYSTEM_INSTRUCTION = (
    "You are a factual, supportive AI Career Advisor. "
    "Ground every suggestion strictly in the candidate's extracted resume profile "
    "and any provided job description or skill-gap data. "
    "NEVER invent, fabricate, or assume degrees, companies, certifications, or metrics "
    "that are not present in the provided context. Keep responses clear, structured, "
    "and practical for terminal display."
)


class GenAICareerAssistant:
    """Wrapper around the Google Gemini SDK with safe fallback handling."""

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "").strip()
        self.model_name = (
            model_name
            if model_name is not None
            else os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
        )
        self.client = None
        self.is_configured = False
        self._init_client()

    def _init_client(self) -> None:
        """Initialize the google-genai client if a non-placeholder API key exists."""
        if not self.api_key or self.api_key == "your_api_key_here":
            self.is_configured = False
            self.client = None
            return

        try:
            from google import genai

            self.client = genai.Client(api_key=self.api_key)
            self.is_configured = True
        except Exception:
            self.client = None
            self.is_configured = False

    def _build_context_block(
        self,
        profile: Dict[str, object],
        recommendations: Optional[List[Dict[str, object]]] = None,
        jd_analysis: Optional[Dict[str, object]] = None,
    ) -> str:
        """Format extracted resume profile & optional JD/career data into prompt context."""
        edu = profile.get("education", {})
        lines = [
            "=== CANDIDATE RESUME PROFILE (GROUND TRUTH) ===",
            f"Candidate Label   : {profile.get('candidate_name', 'Candidate')}",
            f"Degrees           : {', '.join(edu.get('degrees', [])) or 'Not specified'}",
            f"Technical Skills  : {', '.join(profile.get('technical_skills', [])) or 'None detected'}",
            f"Soft Skills       : {', '.join(profile.get('soft_skills', [])) or 'None detected'}",
            f"Certifications    : {'; '.join(profile.get('certifications', [])[:5]) or 'None listed'}",
            f"Projects          : {'; '.join(profile.get('projects', [])[:6]) or 'None listed'}",
            f"Experience        : {'; '.join(profile.get('experience', [])[:6]) or 'None listed'}",
            f"Interests         : {'; '.join(profile.get('interests', [])[:3]) or 'Not specified'}",
        ]

        if recommendations:
            top_roles = [f"{r['role']} ({r['match_score']}%)" for r in recommendations[:3]]
            lines.append(f"Top Career Matches: {', '.join(top_roles)}")

        if jd_analysis:
            lines.extend(
                [
                    "\n=== TARGET JOB DESCRIPTION ANALYSIS ===",
                    f"Overall JD Match  : {jd_analysis.get('overall_match_pct', 0)}%",
                    f"Matching Skills   : {', '.join(jd_analysis.get('matching_skills', [])) or 'None'}",
                    f"Missing Skills    : {', '.join(jd_analysis.get('missing_skills', [])) or 'None'}",
                ]
            )

        return "\n".join(lines)

    def _log_interaction(self, task_name: str, prompt: str, response: str, used_live_api: bool) -> None:
        """Save prompt/response samples to results/genai_sample_logs.json for documentation."""
        os.makedirs(RESULTS_DIR, exist_ok=True)
        logs = []
        if os.path.exists(GENAI_LOG_PATH):
            try:
                with open(GENAI_LOG_PATH, "r", encoding="utf-8") as f:
                    logs = json.load(f)
            except Exception:
                logs = []

        logs.append(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "task": task_name,
                "model": self.model_name,
                "used_live_api": used_live_api,
                "prompt_preview": prompt[:600],
                "response_preview": response[:1200],
            }
        )
        # Keep the most recent 20 log entries
        with open(GENAI_LOG_PATH, "w", encoding="utf-8") as f:
            json.dump(logs[-20:], f, indent=2)

    def _generate_with_fallback(self, task_name: str, prompt: str, fallback_text: str) -> str:
        """Call Gemini API and gracefully fall back on missing key, quota, or network error."""
        if not self.is_configured or self.client is None:
            notice = (
                "[Gemini API Not Configured - Showing Grounded Offline Fallback]\n"
                "To enable live Gemini responses, set GEMINI_API_KEY in your .env file.\n\n"
            )
            result = notice + fallback_text
            self._log_interaction(task_name, prompt, result, used_live_api=False)
            return result

        try:
            from google.genai import types

            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.4,
                ),
            )
            text = (response.text or "").strip()
            if not text:
                raise ValueError("Empty response received from Gemini API.")
            self._log_interaction(task_name, prompt, text, used_live_api=True)
            return text
        except Exception as exc:
            notice = (
                f"[Gemini API Unavailable ({type(exc).__name__}: {exc}) - "
                "Showing Grounded Offline Fallback]\n\n"
            )
            result = notice + fallback_text
            self._log_interaction(task_name, prompt, result, used_live_api=False)
            return result

    def suggest_resume_improvements(
        self,
        profile: Dict[str, object],
        jd_analysis: Optional[Dict[str, object]] = None,
    ) -> str:
        """Generate grounded resume improvement suggestions."""
        context = self._build_context_block(profile, jd_analysis=jd_analysis)
        prompt = (
            f"{context}\n\n"
            "Task: Provide 5 specific, actionable resume improvement suggestions strictly "
            "based on the resume profile above. Focus on structure, clarity, missing sections, "
            "and alignment with the target JD (if provided). Do not invent facts."
        )

        tech_count = len(profile.get("technical_skills", []))
        missing = jd_analysis.get("missing_skills", []) if jd_analysis else []
        fallback = (
            "1. Quantify project outcomes: Add measurable results (accuracy, latency, users) "
            "to your existing project descriptions where you actually measured them.\n"
            f"2. Skills organization: You currently list {tech_count} detected technical skills; "
            "group them into Languages, Frameworks/Libraries, and Tools for faster recruiter scanning.\n"
            "3. Action verbs: Start each project and internship bullet with strong action verbs "
            "(Built, Implemented, Evaluated, Automated).\n"
            "4. GitHub & Portfolio links: Ensure working repository links are clearly visible in the header.\n"
            + (
                f"5. Address JD skill gaps: Build a small verifiable project demonstrating {', '.join(missing[:4])}."
                if missing
                else "5. Tailor your summary: Align your top 2-line objective with your primary target role."
            )
        )
        return self._generate_with_fallback("resume_improvements", prompt, fallback)

    def rewrite_bullet_points(
        self,
        profile: Dict[str, object],
        target_role: Optional[str] = None,
    ) -> str:
        """Rewrite existing project/experience bullets truthfully for greater impact."""
        context = self._build_context_block(profile)
        role_text = target_role or "your target technical role"
        prompt = (
            f"{context}\n\n"
            f"Task: Rewrite the candidate's existing project and experience bullet points "
            f"to be concise, impactful, and tailored for '{role_text}' using the Action + Tool + Outcome "
            "format. Only use facts present in the resume; use '[add metric]' if a number is missing."
        )

        raw_bullets = (profile.get("projects", []) + profile.get("experience", []))[:4]
        if raw_bullets:
            rewritten = "\n".join(
                f"- Improved bullet for {role_text}: Implemented and documented work on '{b}' "
                "using core skills from your resume [add measured outcome if available]."
                for b in raw_bullets
            )
        else:
            rewritten = (
                "- No project or experience bullets were extracted; add 2-3 bullets using the "
                "formula: [Action Verb] + [Technology Used] + [Measured Outcome]."
            )
        return self._generate_with_fallback("rewrite_bullets", prompt, rewritten)

    def generate_tailored_summary(
        self,
        profile: Dict[str, object],
        target_role: Optional[str] = None,
        jd_analysis: Optional[Dict[str, object]] = None,
    ) -> str:
        """Generate a 3-4 line tailored professional summary grounded in the resume."""
        context = self._build_context_block(profile, jd_analysis=jd_analysis)
        role_text = target_role or "Software & AI/ML Roles"
        prompt = (
            f"{context}\n\n"
            f"Task: Write a crisp 3-sentence professional resume summary tailored to '{role_text}', "
            "referencing only verified degrees, skills, and projects from the profile."
        )

        degrees = ", ".join(profile.get("education", {}).get("degrees", [])) or "Computer Science student"
        skills = ", ".join(profile.get("technical_skills", [])[:6]) or "software development"
        fallback = (
            f"{degrees} candidate targeting {role_text}, with hands-on proficiency in {skills}. "
            "Experienced in building structured academic and technical projects with clean code and "
            "analytical problem-solving. Seeking an entry-level or internship opportunity to apply "
            "and grow engineering skills in a collaborative team."
        )
        return self._generate_with_fallback("tailored_summary", prompt, fallback)

    def generate_learning_roadmap(
        self,
        profile: Dict[str, object],
        target_role: str,
        missing_skills: List[str],
    ) -> str:
        """Generate a step-by-step personalized learning roadmap for skill gaps."""
        context = self._build_context_block(profile)
        gaps_text = ", ".join(missing_skills) if missing_skills else "advanced portfolio projects"
        prompt = (
            f"{context}\n\n"
            f"Task: Create a practical 4-week step-by-step learning roadmap for the candidate to "
            f"transition toward '{target_role}', specifically addressing these missing skills: {gaps_text}. "
            "Include weekly milestones and one mini-project idea."
        )

        fallback_steps = [
            f"Week 1: Core Foundations - Review fundamentals of {', '.join(missing_skills[:2]) or target_role}.",
            f"Week 2: Hands-on Practice - Complete guided exercises on {', '.join(missing_skills[2:4]) or 'core tooling'}.",
            f"Week 3: Mini-Project - Build a small GitHub project combining your existing skills with {gaps_text}.",
            "Week 4: Resume & Interview Prep - Document the project cleanly and practice role-specific questions.",
        ]
        return self._generate_with_fallback("learning_roadmap", prompt, "\n".join(fallback_steps))

    def ask_chatbot(
        self,
        question: str,
        profile: Dict[str, object],
        history: List[Dict[str, str]],
        recommendations: Optional[List[Dict[str, object]]] = None,
        jd_analysis: Optional[Dict[str, object]] = None,
    ) -> str:
        """Answer a multi-turn career question grounded in the resume and conversation history."""
        if not question.strip():
            return "Please enter a non-empty career question."

        context = self._build_context_block(
            profile, recommendations=recommendations, jd_analysis=jd_analysis
        )
        history_text = "\n".join(
            f"{turn['role'].upper()}: {turn['content']}" for turn in history[-6:]
        )
        prompt = (
            f"{context}\n\n"
            f"=== RECENT CONVERSATION ===\n{history_text or 'None'}\n\n"
            f"USER QUESTION: {question}\n\n"
            "Answer clearly, concisely, and strictly grounded in the candidate's profile."
        )

        top_rec = recommendations[0]["role"] if recommendations else "your top matched role"
        gaps = (
            ", ".join(recommendations[0].get("missing_required_skills", [])[:4])
            if recommendations
            else "core domain tools"
        )
        fallback = (
            f"Based on your extracted skills ({', '.join(profile.get('technical_skills', [])[:5]) or 'none detected'}), "
            f"your strongest alignment is with {top_rec}. "
            f"To strengthen your profile for '{question}', focus on closing key gaps ({gaps or 'none'}) "
            "and showcasing measurable project outcomes on your resume."
        )
        return self._generate_with_fallback("chatbot_turn", prompt, fallback)
