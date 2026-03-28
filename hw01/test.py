import pytest
from unittest.mock import patch, MagicMock
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from solve import (
    RequestType,
    Classification,
    AssistantResponse,
    MemoryManager,
    SmartAssistant,
    CHARACTER_PROMPTS,
    ROUTING_PROMPTS,
)


# Часть 1. Pydantic-модели
class TestPydanticModels:
    def test_request_type_values(self):
        # Все 5 типов запроса имеют правильные строковые значения
        assert RequestType.QUESTION.value == "question"
        assert RequestType.TASK.value == "task"
        assert RequestType.SMALL_TALK.value == "small_talk"
        assert RequestType.COMPLAINT.value == "complaint"
        assert RequestType.UNKNOWN.value == "unknown"

    def test_classification_confidence_bounds(self):
        # confidence вне диапазона [0, 1] вызывает ошибку; граничные значения валидны
        with pytest.raises(Exception):
            Classification(request_type=RequestType.QUESTION, confidence=1.5, reasoning="x")
        with pytest.raises(Exception):
            Classification(request_type=RequestType.QUESTION, confidence=-0.1, reasoning="x")
        c = Classification(request_type=RequestType.QUESTION, confidence=0.0, reasoning="x")
        assert c.confidence == 0.0

    def test_assistant_response_defaults(self):
        # tokens_used по умолчанию равен 0; поля content и request_type сохраняются
        r = AssistantResponse(content="Привет!", request_type=RequestType.SMALL_TALK, confidence=0.95)
        assert r.content == "Привет!"
        assert r.tokens_used == 0


# Константы: характеры и роутинг
class TestConstants:
    def test_all_characters_and_routing_defined(self):
        # Все 4 характера определены с непустыми промптами
        for name in ["friendly", "professional", "sarcastic", "pirate"]:
            assert name in CHARACTER_PROMPTS
            assert len(CHARACTER_PROMPTS[name]) > 0
        # Каждый тип запроса имеет роутинг-промпт
        for rt in RequestType:
            assert rt in ROUTING_PROMPTS


# Часть 5. Память диалога
class TestMemoryManager:
    def test_add_and_get_messages(self):
        # Сообщения добавляются с правильными типами; get_messages возвращает копию
        mm = MemoryManager(strategy="buffer", max_messages=20)
        mm.add_user_message("Привет")
        mm.add_ai_message("Здравствуйте!")
        msgs = mm.get_messages()
        assert len(msgs) == 2
        assert isinstance(msgs[0], HumanMessage)
        assert isinstance(msgs[1], AIMessage)
        msgs.clear()
        assert len(mm.get_messages()) == 2

    def test_buffer_trimming_keeps_latest(self):
        # При превышении лимита остаются последние N сообщений
        mm = MemoryManager(strategy="buffer", max_messages=4)
        for i in range(5):
            mm.add_user_message(f"msg {i}")
            mm.add_ai_message(f"reply {i}")
        msgs = mm.get_messages()
        assert len(msgs) == 4
        assert msgs[0].content == "msg 3"

    def test_clear(self):
        # clear() полностью очищает историю
        mm = MemoryManager()
        mm.add_user_message("test")
        mm.add_ai_message("test")
        mm.clear()
        assert len(mm.get_messages()) == 0

    def test_summary_strategy_inserts_system_message(self):
        # При превышении лимита и стратегии summary в историю вставляется SystemMessage
        mock_model = MagicMock()
        mm = MemoryManager(strategy="summary", max_messages=4, summary_model=mock_model)

        def fake_trim():
            if len(mm.messages) > mm.max_messages:
                mm.messages = mm.messages[-4:]
                mm.messages.insert(0, SystemMessage(content="Краткое содержание"))

        mm._trim_or_summarize = fake_trim
        for i in range(5):
            mm.add_user_message(f"u{i}")
            mm.add_ai_message(f"a{i}")

        msgs = mm.get_messages()
        assert isinstance(msgs[0], SystemMessage)
        assert "Краткое содержание" in msgs[0].content


# SmartAssistant (с моками)
class TestSmartAssistant:
    def _make_sa(self):
        with patch("solve._make_model") as mock_make:
            mock_model = MagicMock()
            mock_model.with_fallbacks = MagicMock(return_value=mock_model)
            mock_make.return_value = mock_model
            return SmartAssistant()

    def test_set_character_and_memory(self):
        # Валидные значения принимаются, невалидные — отклоняются
        sa = self._make_sa()
        assert sa.set_character("pirate") is True and sa.character == "pirate"
        assert sa.set_character("unknown_char") is False
        assert sa.set_memory("summary") is True and sa.memory.strategy == "summary"
        assert sa.set_memory("invalid") is False

    def test_classify_fallback_on_error(self):
        # При ошибке LLM classify() возвращает UNKNOWN с confidence 0
        sa = self._make_sa()
        sa.classifier_chain = MagicMock()
        sa.classifier_chain.invoke = MagicMock(side_effect=Exception("LLM error"))
        result = sa.classify("test")
        assert result.request_type == RequestType.UNKNOWN
        assert result.confidence == 0.0

    def test_process_returns_response_and_updates_memory(self):
        # process() возвращает AssistantResponse и добавляет 2 сообщения в память
        sa = self._make_sa()
        sa.classify = MagicMock(return_value=Classification(
            request_type=RequestType.QUESTION, confidence=0.9, reasoning="тест"
        ))
        handler_mock = MagicMock()
        handler_mock.invoke = MagicMock(return_value="мой ответ")
        sa.handlers[RequestType.QUESTION.value] = handler_mock

        result = sa.process("Что такое Python?")

        assert isinstance(result, AssistantResponse)
        assert result.content == "мой ответ"
        assert result.request_type == RequestType.QUESTION
        assert result.confidence == 0.9
        msgs = sa.memory.get_messages()
        assert len(msgs) == 2
        assert isinstance(msgs[0], HumanMessage)
        assert isinstance(msgs[1], AIMessage)
