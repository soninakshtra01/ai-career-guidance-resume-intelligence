from unittest.mock import MagicMock

from genai_assistant import GenAICareerAssistant
from nlp_pipeline import build_candidate_profile


def _demo_profile():
    return build_candidate_profile(
        {
            "file_name": "demo.pdf",
            "candidate_name": "Test Candidate",
            "contact_summary": {},
            "education": {"degrees": ["B.Tech"]},
            "certifications": [],
            "projects": ["Built CLI Resume Analyzer in Python"],
            "experience": [],
            "interests": ["AI"],
            "raw_text": "B.Tech CSE. Python, Pandas, Scikit-learn, Git.",
        }
    )


def test_missing_api_key_uses_graceful_fallback():
    assistant = GenAICareerAssistant(api_key="")
    assert not assistant.is_configured
    output = assistant.suggest_resume_improvements(_demo_profile())
    assert "Offline Fallback" in output


def test_placeholder_api_key_treated_as_unconfigured():
    assistant = GenAICareerAssistant(api_key="your_api_key_here")
    assert not assistant.is_configured


def test_mocked_live_gemini_response():
    assistant = GenAICareerAssistant(api_key="")
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = "Mocked Gemini career guidance grounded in Python and Scikit-learn."
    mock_client.models.generate_content.return_value = mock_response

    assistant.client = mock_client
    assistant.is_configured = True

    output = assistant.generate_tailored_summary(_demo_profile(), target_role="ML Engineer")
    assert "Mocked Gemini career guidance" in output


def test_api_exception_falls_back_gracefully():
    assistant = GenAICareerAssistant(api_key="")
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError("Quota exceeded")
    assistant.client = mock_client
    assistant.is_configured = True

    output = assistant.ask_chatbot("What should I learn next?", _demo_profile(), history=[])
    assert "Offline Fallback" in output
    assert "Quota exceeded" in output
