import pymupdf as fitz
import pytest

from resume_parser import (
    extract_text_from_pdf,
    mask_email,
    mask_phone,
    parse_resume,
    validate_pdf_path,
)


def test_validate_missing_file(tmp_path):
    missing = tmp_path / "does_not_exist.pdf"
    with pytest.raises(FileNotFoundError):
        validate_pdf_path(str(missing))


def test_validate_non_pdf_extension(tmp_path):
    txt_file = tmp_path / "resume.txt"
    txt_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="\\.pdf"):
        validate_pdf_path(str(txt_file))


def test_validate_empty_pdf_file(tmp_path):
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        validate_pdf_path(str(empty_pdf))


def test_corrupt_pdf_raises_error(tmp_path):
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"not a valid pdf content")
    with pytest.raises(ValueError, match="corrupt|Failed"):
        extract_text_from_pdf(str(corrupt_pdf))


def test_blank_pdf_no_text_raises_error(tmp_path):
    blank_pdf = tmp_path / "blank.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(str(blank_pdf))
    doc.close()

    with pytest.raises(ValueError, match="No extractable text"):
        extract_text_from_pdf(str(blank_pdf))


def test_valid_pdf_parsing_and_pii_masking(tmp_path):
    pdf_file = tmp_path / "valid_resume.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (50, 50),
        (
            "Aarav Sharma\n"
            "aarav.sharma@example.com | +91 9876543210\n"
            "Education\n"
            "B.Tech in Computer Science (AI/ML), 2027, CGPA: 8.7/10\n"
            "Skills\n"
            "Python, Scikit-learn, Pandas, SQL, Git\n"
            "Projects\n"
            "Student Performance Predictor using Python and Scikit-learn\n"
        ),
    )
    doc.save(str(pdf_file))
    doc.close()

    parsed = parse_resume(str(pdf_file))
    assert parsed["candidate_name"] == "Aarav Sharma"
    assert "B.Tech" in parsed["education"]["degrees"]
    assert "aarav.sharma@example.com" not in parsed["contact_summary"]["email_masked"]
    assert parsed["contact_summary"]["email_masked"].endswith("@example.com")
    assert mask_email("ab@test.com") == "**@test.com"
    assert mask_phone("9876543210").endswith("10")
