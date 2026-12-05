"""
resume_parser.py
----------------
Validates and extracts text from PDF resumes using PyMuPDF (fitz), masks
sensitive personal contact details for safe logging, and parses structured
resume sections (education, skills, certifications, projects, experience,
and interests).
"""

import os
import re
from typing import Dict, List

import pymupdf as fitz  # PyMuPDF

# Common section heading aliases found in technical resumes
SECTION_HEADERS = {
    "education": ["education", "academic background", "qualifications", "academic details"],
    "skills": ["skills", "technical skills", "core competencies", "technologies", "skill set"],
    "certifications": ["certifications", "certificates", "licenses & certifications", "courses"],
    "projects": ["projects", "academic projects", "personal projects", "key projects"],
    "experience": ["experience", "work experience", "internships", "professional experience", "employment"],
    "interests": ["interests", "professional interests", "career objective", "objective", "target domains", "summary"],
}

DEGREE_PATTERN = re.compile(
    r"\b(B\.?\s?Tech|B\.?\s?E\.?|B\.?\s?Sc\.?|BCA|M\.?\s?Tech|M\.?\s?E\.?|M\.?\s?Sc\.?|MCA|MBA|Ph\.?D\.?|Bachelor|Master)\b",
    re.IGNORECASE,
)
YEAR_PATTERN = re.compile(r"\b(19\d{2}|20[0-3]\d)\b")
GPA_PATTERN = re.compile(
    r"(?:CGPA|GPA|Percentage|Marks)\s*[:\-]?\s*(\d{1,2}(?:\.\d{1,2})?(?:\s*/\s*10|\s*%)?)",
    re.IGNORECASE,
)
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(r"(?:\+?\d{1,3}[\s\-]?)?(?:\(?\d{3,5}\)?[\s\-]?)?\d{3,5}[\s\-]?\d{4}")


def validate_pdf_path(pdf_path: str) -> str:
    """
    Validate that the given path exists, points to a file with a .pdf
    extension, and is non-empty.
    """
    if not pdf_path or not isinstance(pdf_path, str):
        raise ValueError("Resume path must be a non-empty string.")

    cleaned_path = os.path.abspath(pdf_path.strip().strip('"').strip("'"))

    if not os.path.exists(cleaned_path):
        raise FileNotFoundError(f"Resume file not found: '{cleaned_path}'")
    if not os.path.isfile(cleaned_path):
        raise ValueError(f"Path is not a file: '{cleaned_path}'")
    if not cleaned_path.lower().endswith(".pdf"):
        raise ValueError("Invalid file format. Only '.pdf' resume files are supported.")
    if os.path.getsize(cleaned_path) == 0:
        raise ValueError("The provided PDF file is empty (0 bytes).")

    return cleaned_path


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract plain text from all pages of a PDF resume using PyMuPDF (fitz).
    Raises clear errors for corrupt, encrypted, or scanned/image-only PDFs.
    """
    valid_path = validate_pdf_path(pdf_path)

    try:
        doc = fitz.open(valid_path)
    except Exception as exc:
        raise ValueError(f"Failed to open PDF (corrupt or invalid file): {exc}") from exc

    try:
        if doc.is_encrypted:
            raise ValueError("PDF is password-protected/encrypted and cannot be parsed.")

        pages_text = []
        for page in doc:
            page_text = page.get_text("text")
            if page_text:
                pages_text.append(page_text)

        full_text = "\n".join(pages_text).strip()
        if not full_text:
            raise ValueError(
                "No extractable text found in PDF. The file may be a scanned image "
                "without an embedded text layer."
            )
        return full_text
    finally:
        doc.close()


def mask_email(email: str) -> str:
    """Mask an email address so sensitive personal data is not exposed in logs."""
    local, _, domain = email.partition("@")
    if len(local) <= 2:
        masked_local = "*" * len(local)
    else:
        masked_local = local[0] + "*" * (len(local) - 2) + local[-1]
    return f"{masked_local}@{domain}"


def mask_phone(phone: str) -> str:
    """Mask a phone number keeping only the last 2 digits visible."""
    digits = re.sub(r"\D", "", phone)
    if len(digits) < 6:
        return "***"
    return "*" * (len(digits) - 2) + digits[-2:]


def extract_contact_summary(text: str) -> Dict[str, object]:
    """Extract masked contact metadata without storing raw PII in logs."""
    emails = EMAIL_PATTERN.findall(text)
    phones = [
        p.strip()
        for p in PHONE_PATTERN.findall(text)
        if len(re.sub(r"\D", "", p)) >= 10
    ]
    return {
        "email_masked": mask_email(emails[0]) if emails else "Not provided",
        "phone_masked": mask_phone(phones[0]) if phones else "Not provided",
        "has_github": bool(re.search(r"github\.com", text, re.IGNORECASE)),
        "has_linkedin": bool(re.search(r"linkedin\.com", text, re.IGNORECASE)),
    }


def extract_candidate_name(text: str) -> str:
    """Infer candidate name from the top non-empty line, avoiding contact lines."""
    for line in text.splitlines():
        clean = line.strip()
        if not clean:
            continue
        if EMAIL_PATTERN.search(clean) or re.search(r"https?://|github|linkedin|\d{5,}", clean, re.I):
            continue
        if len(clean.split()) <= 5 and len(clean) <= 50:
            return clean
    return "Candidate"


def split_into_sections(text: str) -> Dict[str, List[str]]:
    """
    Split resume text into logical sections using common heading heuristics.
    Lines appearing before the first recognized heading go into 'header'.
    """
    sections: Dict[str, List[str]] = {key: [] for key in SECTION_HEADERS}
    sections["header"] = []

    current_section = "header"
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        normalized_heading = re.sub(r"[:\-_|]+$", "", line.lower()).strip()
        matched_section = None
        for section_key, aliases in SECTION_HEADERS.items():
            if normalized_heading in aliases:
                matched_section = section_key
                break

        if matched_section:
            current_section = matched_section
        else:
            sections[current_section].append(line)

    return sections


def parse_education(education_lines: List[str], full_text: str) -> Dict[str, object]:
    """Extract degree names, graduation years, and CGPA/percentage from education lines."""
    source_text = "\n".join(education_lines) if education_lines else full_text
    degrees = sorted(set(m.strip() for m in DEGREE_PATTERN.findall(source_text)))
    years = sorted(set(YEAR_PATTERN.findall(source_text)))
    gpas = [m.strip() for m in GPA_PATTERN.findall(source_text)]

    return {
        "degrees": degrees,
        "years": years,
        "scores": gpas,
        "details": education_lines,
    }


def parse_resume(pdf_path: str) -> Dict[str, object]:
    """
    Full resume parsing entry point:
    Validate PDF -> Extract text -> Mask PII -> Structure sections.
    """
    raw_text = extract_text_from_pdf(pdf_path)
    sections = split_into_sections(raw_text)

    parsed = {
        "file_name": os.path.basename(pdf_path),
        "candidate_name": extract_candidate_name(raw_text),
        "contact_summary": extract_contact_summary(raw_text),
        "education": parse_education(sections["education"], raw_text),
        "skills_lines": sections["skills"],
        "certifications": sections["certifications"],
        "projects": sections["projects"],
        "experience": sections["experience"],
        "interests": sections["interests"],
        "raw_text": raw_text,
    }
    return parsed


if __name__ == "__main__":
    sample_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sample_resumes")
    if os.path.exists(sample_dir):
        pdfs = [f for f in os.listdir(sample_dir) if f.lower().endswith(".pdf")]
        if pdfs:
            result = parse_resume(os.path.join(sample_dir, pdfs[0]))
            print(f"Parsed Resume : {result['file_name']}")
            print(f"Candidate     : {result['candidate_name']}")
            print(f"Contact       : {result['contact_summary']}")
            print(f"Education     : {result['education']['degrees']}")
            print(f"Projects count: {len(result['projects'])}")
        else:
            print("No sample PDFs found yet.")
