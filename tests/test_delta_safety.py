from pathlib import Path

from local_pdf_translator.delta_agent_adapter import DeltaAgentConfig
from local_pdf_translator.delta_agent_adapter import DeltaAgentTranslator


def make_agent() -> DeltaAgentTranslator:
    return DeltaAgentTranslator(
        DeltaAgentConfig(
            repo_dir=Path("vendor/DocMTAgent"),
            base_url="http://127.0.0.1:8000/v1",
            api_key="test",
            model="test-model",
        )
    )


def test_delta_memory_rejects_prompt_label_leakage() -> None:
    agent = make_agent()
    source = (
        "Context engineering provides the operational details an agent needs "
        "before it chooses the next tool call."
    )
    target = (
        "<English source> Context engineering provides the operational details. "
        "<Korean translation> 컨텍스트 엔지니어링은 필요한 운영 세부 정보를 제공합니다."
    )

    assert not agent._memory_eligible(source, target)


def test_delta_memory_rejects_pdf_code_fragments() -> None:
    agent = make_agent()

    assert not agent._memory_source_eligible('"trend{v1}name": "AI-Powered Personalization",')
    assert not agent._memory_source_eligible("extract {v1}ChatPromptTemplate.from")


def test_delta_memory_accepts_clean_translation_pair() -> None:
    agent = make_agent()
    source = (
        "Prompt chaining decomposes a complex task into a sequence of smaller "
        "steps with explicit intermediate outputs."
    )
    target = "프롬프트 체이닝은 복잡한 작업을 명시적인 중간 출력이 있는 더 작은 단계의 순서로 나눕니다."

    assert agent._memory_eligible(source, target)
