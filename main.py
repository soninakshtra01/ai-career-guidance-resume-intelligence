"""
main.py
-------
Command-line entry point for the AI-Powered Career Guidance and Resume
Intelligence System. Supports both an interactive menu and direct CLI arguments.
"""

import argparse
import os
from typing import Dict, List, Optional

from career_matcher import (
    BASE_DIR,
    analyze_job_description,
    recommend_careers,
    train_and_evaluate_career_models,
)
from genai_assistant import GenAICareerAssistant
from nlp_pipeline import build_candidate_profile
from resume_parser import parse_resume

SAMPLE_RESUME_DEFAULT = os.path.join(
    BASE_DIR, "data", "sample_resumes", "sample_ai_ml_resume.pdf"
)


def print_profile_summary(profile: Dict[str, object]) -> None:
    """Display the extracted & normalized resume profile safely (masked PII)."""
    edu = profile.get("education", {})
    contact = profile.get("contact_summary", {})
    print("\n" + "=" * 65)
    print("EXTRACTED RESUME PROFILE")
    print("=" * 65)
    print(f"File              : {profile.get('file_name')}")
    print(f"Candidate         : {profile.get('candidate_name')}")
    print(f"Masked Email      : {contact.get('email_masked')}")
    print(f"Masked Phone      : {contact.get('phone_masked')}")
    print(f"Degrees           : {', '.join(edu.get('degrees', [])) or 'Not detected'}")
    print(f"Technical Skills  : {', '.join(profile.get('technical_skills', [])) or 'None detected'}")
    print(f"Soft Skills       : {', '.join(profile.get('soft_skills', [])) or 'None detected'}")
    print(f"Certifications    : {len(profile.get('certifications', []))} item(s)")
    print(f"Projects          : {len(profile.get('projects', []))} line(s)")
    print(f"Experience        : {len(profile.get('experience', []))} line(s)")


def print_career_recommendations(recommendations: List[Dict[str, object]]) -> None:
    """Display ranked career matches with skill overlaps and missing skills."""
    print("\n" + "=" * 65)
    print("TOP CAREER RECOMMENDATIONS (TF-IDF + SKILL OVERLAP)")
    print("=" * 65)
    for idx, rec in enumerate(recommendations, start=1):
        print(f"\n{idx}. {rec['role']} ({rec['domain']})")
        print(
            f"   Overall Match: {rec['match_score']:.2f}% | "
            f"TF-IDF Sim: {rec['tfidf_similarity']:.2f}% | "
            f"Skill Overlap: {rec['skill_overlap_score']:.2f}%"
        )
        print(f"   Matched Skills         : {', '.join(rec['matched_skills']) or 'None'}")
        print(
            f"   Missing Required Skills: {', '.join(rec['missing_required_skills']) or 'None'}"
        )


def print_jd_analysis(jd_result: Dict[str, object]) -> None:
    """Display structured Job Description skill-gap report."""
    print("\n" + "=" * 65)
    print("JOB DESCRIPTION (JD) SKILL-GAP REPORT")
    print("=" * 65)
    print(f"Overall JD Match    : {jd_result['overall_match_pct']:.2f}%")
    print(f"TF-IDF Similarity   : {jd_result['tfidf_similarity_pct']:.2f}%")
    print(f"Skill Coverage      : {jd_result['skill_coverage_pct']:.2f}%")
    print(f"JD Required Skills  : {', '.join(jd_result['jd_skills_required']) or 'None detected'}")
    print(f"Matching Skills     : {', '.join(jd_result['matching_skills']) or 'None'}")
    print(f"Missing Skill Gaps  : {', '.join(jd_result['missing_skills']) or 'None'}")


def handle_load_resume() -> Optional[Dict[str, object]]:
    """Prompt for a PDF resume path (with sample default option) and parse it."""
    print(f"\nTip: Press Enter to use sample resume ({SAMPLE_RESUME_DEFAULT})")
    path_input = input("Enter path to resume PDF: ").strip()
    target_path = path_input if path_input else SAMPLE_RESUME_DEFAULT

    try:
        parsed = parse_resume(target_path)
        profile = build_candidate_profile(parsed)
        print_profile_summary(profile)
        return profile
    except Exception as exc:
        print(f"\n[Error] Could not process resume: {exc}")
        return None


def handle_jd_analysis(profile: Dict[str, object]) -> Optional[Dict[str, object]]:
    """Prompt for a JD file path or pasted text and run skill-gap analysis."""
    print("\nChoose Job Description input method:")
    print("  1. Provide a .txt or .md file path")
    print("  2. Paste Job Description text directly")
    mode = input("Select (1 or 2): ").strip()

    try:
        if mode == "1":
            jd_path = input("Enter JD file path: ").strip()
            result = analyze_job_description(profile, jd_path)
        elif mode == "2":
            print("Paste JD text below (enter an empty line to finish):")
            lines = []
            while True:
                line = input()
                if line == "":
                    break
                lines.append(line)
            result = analyze_job_description(profile, "\n".join(lines))
        else:
            print("[Invalid Choice] Returning to main menu.")
            return None

        print_jd_analysis(result)
        return result
    except Exception as exc:
        print(f"\n[Error] JD analysis failed: {exc}")
        return None


def handle_genai_menu(
    assistant: GenAICareerAssistant,
    profile: Dict[str, object],
    recommendations: Optional[List[Dict[str, object]]],
    jd_analysis: Optional[Dict[str, object]],
) -> None:
    """Sub-menu for GenAI career features."""
    top_role = recommendations[0]["role"] if recommendations else "Target Technical Role"
    missing_skills = (
        jd_analysis["missing_skills"]
        if jd_analysis
        else (recommendations[0]["missing_required_skills"] if recommendations else [])
    )

    while True:
        print("\n" + "-" * 55)
        print("GENAI CAREER ASSISTANT (GOOGLE GEMINI)")
        print("-" * 55)
        print("1. Resume Improvement Suggestions")
        print("2. Rewrite Project & Experience Bullet Points")
        print("3. Generate Tailored Professional Summary")
        print("4. Generate Step-by-Step Learning Roadmap")
        print("5. Back to Main Menu")

        sub_choice = input("Choose an option (1-5): ").strip()
        if sub_choice == "1":
            print("\n" + assistant.suggest_resume_improvements(profile, jd_analysis=jd_analysis))
        elif sub_choice == "2":
            print("\n" + assistant.rewrite_bullet_points(profile, target_role=top_role))
        elif sub_choice == "3":
            print(
                "\n"
                + assistant.generate_tailored_summary(
                    profile, target_role=top_role, jd_analysis=jd_analysis
                )
            )
        elif sub_choice == "4":
            print(
                "\n"
                + assistant.generate_learning_roadmap(
                    profile, target_role=top_role, missing_skills=missing_skills
                )
            )
        elif sub_choice == "5":
            break
        else:
            print("[Invalid Choice] Please enter 1-5.")


def handle_chatbot(
    assistant: GenAICareerAssistant,
    profile: Dict[str, object],
    recommendations: Optional[List[Dict[str, object]]],
    jd_analysis: Optional[Dict[str, object]],
) -> None:
    """Multi-turn interactive CLI Career Chatbot grounded in the candidate's resume."""
    print("\n" + "=" * 65)
    print("INTERACTIVE CLI CAREER CHATBOT (type 'exit' to return)")
    print("=" * 65)
    history: List[Dict[str, str]] = []

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ("exit", "quit", "q"):
            print("Exiting Career Chatbot.")
            break
        if not question:
            print("Please type a question or 'exit'.")
            continue

        answer = assistant.ask_chatbot(
            question=question,
            profile=profile,
            history=history,
            recommendations=recommendations,
            jd_analysis=jd_analysis,
        )
        print(f"\nAdvisor: {answer}")
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})


def run_interactive_cli() -> None:
    """Main interactive CLI loop."""
    profile: Optional[Dict[str, object]] = None
    recommendations: Optional[List[Dict[str, object]]] = None
    jd_analysis: Optional[Dict[str, object]] = None
    assistant = GenAICareerAssistant()

    while True:
        print("\n" + "=" * 65)
        print("  AI-POWERED CAREER GUIDANCE & RESUME INTELLIGENCE SYSTEM")
        print("=" * 65)
        print(f"Loaded Resume : {profile['file_name'] if profile else 'None'}")
        print(f"Gemini Status : {'Configured' if assistant.is_configured else 'Offline Fallback Mode'}")
        print("-" * 65)
        print("1. Parse & Analyze Resume PDF")
        print("2. Get Career Path Recommendations")
        print("3. Analyze Job Description (JD) & Skill Gaps")
        print("4. GenAI Resume & Roadmap Assistant")
        print("5. Interactive CLI Career Chatbot")
        print("6. Train & Evaluate ML / Ranking Models")
        print("7. Exit")
        print("-" * 65)

        choice = input("Enter your choice (1-7): ").strip()

        if choice == "1":
            loaded = handle_load_resume()
            if loaded is not None:
                profile = loaded
                recommendations = recommend_careers(profile, top_k=5)
                jd_analysis = None

        elif choice == "2":
            if profile is None:
                print("\n[Info] Please load a resume first (Option 1).")
                continue
            recommendations = recommend_careers(profile, top_k=5)
            print_career_recommendations(recommendations)

        elif choice == "3":
            if profile is None:
                print("\n[Info] Please load a resume first (Option 1).")
                continue
            jd_analysis = handle_jd_analysis(profile)

        elif choice == "4":
            if profile is None:
                print("\n[Info] Please load a resume first (Option 1).")
                continue
            handle_genai_menu(assistant, profile, recommendations, jd_analysis)

        elif choice == "5":
            if profile is None:
                print("\n[Info] Please load a resume first (Option 1).")
                continue
            handle_chatbot(assistant, profile, recommendations, jd_analysis)

        elif choice == "6":
            print("\nRunning model training and evaluation...")
            meta = train_and_evaluate_career_models()
            print(f"Best Classifier : {meta['best_classifier']}")
            print(f"Ranking Metrics : {meta['ranking_metrics']}")
            print("Saved artifacts to models/ and results/.")

        elif choice == "7":
            print("\nThank you for using Career Guidance & Resume Intelligence System. Goodbye!")
            break

        else:
            print("\n[Invalid Choice] Please select an option from 1 to 7.")


def main() -> None:
    """Support both direct CLI flags and the interactive menu."""
    parser = argparse.ArgumentParser(
        description="AI-Powered Career Guidance and Resume Intelligence System (CLI)"
    )
    parser.add_argument("--resume", type=str, help="Path to a resume PDF file")
    parser.add_argument("--jd", type=str, help="Path to a .txt/.md job description file")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run baseline ML & TF-IDF ranking evaluation and exit",
    )
    args = parser.parse_args()

    if args.evaluate:
        meta = train_and_evaluate_career_models()
        print("Evaluation Complete.")
        print("Best Classifier:", meta["best_classifier"])
        print("Ranking Metrics:", meta["ranking_metrics"])
        return

    if args.resume:
        parsed = parse_resume(args.resume)
        profile = build_candidate_profile(parsed)
        print_profile_summary(profile)
        recs = recommend_careers(profile, top_k=5)
        print_career_recommendations(recs)
        if args.jd:
            jd_res = analyze_job_description(profile, args.jd)
            print_jd_analysis(jd_res)
        return

    run_interactive_cli()


if __name__ == "__main__":
    main()
