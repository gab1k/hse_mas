import pytest
from unittest.mock import patch, MagicMock
from langchain_core.messages import HumanMessage, AIMessage

from solve import (
    RequestType,
    Classification,
    AssistantResponse,
    MemoryManager,
    SmartAssistant,
    CHARACTER_PROMPTS,
    ROUTING_PROMPTS,
)


class TestPydanticModels:
    def test_request_type_values(self):
        assert RequestType.QUESTION.value == "question"
        assert RequestType.TASK.value == "task"
        assert RequestType.SMALL_TALK.value == "small_talk"
        assert RequestType.COMPLAINT.value == "complaint"
        assert RequestType.UNKNOWN.value == "unknown"

    def test_classification_valid(self):
        c = Classification(
            request_type=RequestType.QUESTION,
            confidence=0.9,
            reasoning="Это вопрос",
        )
        assert c.request_type == RequestType.QUESTION
        assert c.confidence == 0.9

    def test_classification_confidence_bounds(self):
        with pytest.raises(Exception):
            Classification(request_type=RequestType.QUESTION, confidence=1.5, reasoning="x")
        with pytest.raises(Exception):
            Classification(request_type=RequestType.QUESTION, confidence=-0.1, reasoning="x")

    def test_assistant_response(self):
        r = AssistantResponse(
            content="Привет!",
            request_type=RequestType.SMALL_TALK,
            confidence=0.95,
            tokens_used=10,
        )
        assert r.content == "Привет!"
        assert r.tokens_used == 10


class TestMemoryManager:
    def test_add_messages(self):
        mm = MemoryManager(strategy="buffer", max_messages=20)
        mm.add_user_message("Привет")
        mm.add_ai_message("Здравствуйте!")
        msgs = mm.get_messages()
        assert len(msgs) == 2
        assert isinstance(msgs[0], HumanMessage)
        assert isinstance(msgs[1], AIMessage)

    def test_buffer_trimming(self):
        mm = MemoryManager(strategy="buffer", max_messages=4)
        for i in range(5):
            mm.add_user_message(f"msg {i}")
            mm.add_ai_message(f"reply {i}")
        assert len(mm.get_messages()) == 4

    def test_clear(self):
        mm = MemoryManager()
        mm.add_user_message("test")
        mm.add_ai_message("test")
        mm.clear()
        assert len(mm.get_messages()) == 0

    def test_get_messages_returns_copy(self):
        mm = MemoryManager()
        mm.add_user_message("test")
        msgs = mm.get_messages()
        msgs.clear()
        assert len(mm.get_messages()) == 1


class TestConstants:
    def test_all_characters_defined(self):
        for name in ["friendly", "professional", "sarcastic", "pirate"]:
            assert name in CHARACTER_PROMPTS

    def test_all_request_types_have_routing_prompt(self):
        for rt in RequestType:
            assert rt in ROUTING_PROMPTS


class TestSmartAssistant:
    @patch("solve._make_model")
    def test_set_character(self, mock_make):
        mock_make.return_value = MagicMock()
        mock_make.return_value.with_fallbacks = MagicMock(return_value=MagicMock())
        sa = SmartAssistant()
        assert sa.set_character("sarcastic") is True
        assert sa.character == "sarcastic"
        assert sa.set_character("nonexistent") is False

    @patch("solve._make_model")
    def test_set_memory(self, mock_make):
        mock_make.return_value = MagicMock()
        mock_make.return_value.with_fallbacks = MagicMock(return_value=MagicMock())
        sa = SmartAssistant()
        assert sa.set_memory("summary") is True
        assert sa.memory.strategy == "summary"
        assert sa.set_memory("invalid") is False

    @patch("solve._make_model")
    def test_classify_fallback_on_error(self, mock_make):
        mock_model = MagicMock()
        mock_make.return_value = mock_model
        mock_model.with_fallbacks = MagicMock(return_value=mock_model)
        # Make the chain raise
        mock_model.__or__ = MagicMock(side_effect=Exception("fail"))

        sa = SmartAssistant()
        # Force classifier to fail
        sa.classifier_chain = MagicMock()
        sa.classifier_chain.invoke = MagicMock(side_effect=Exception("LLM error"))
        result = sa.classify("test")
        assert result.request_type == RequestType.UNKNOWN
        assert result.confidence == 0.0
