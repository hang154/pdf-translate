from unittest.mock import Mock, patch

from local_pdf_translator.openai_client import healthcheck


def test_healthcheck_uses_openai_compatible_endpoint() -> None:
    choice = Mock()
    choice.message.content = "안녕하세요"
    response = Mock()
    response.choices = [choice]

    with patch("local_pdf_translator.openai_client.OpenAI") as client_cls:
        client = client_cls.return_value
        client.chat.completions.create.return_value = response

        assert healthcheck("http://localhost:8000/v1", "qwen35-2b-fp8kv") == "안녕하세요"
        client_cls.assert_called_once()
        client.chat.completions.create.assert_called_once()
