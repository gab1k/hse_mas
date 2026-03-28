import os
import argparse
from enum import Enum
from typing import List

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langchain_openai import ChatOpenAI
from langchain_core.globals import set_llm_cache
from langchain_core.caches import InMemoryCache

load_dotenv()


DEFAULT_MODEL = "qwen/qwen-turbo"
CLASSIFIER_MODEL = "mistralai/mistral-small-3.1-24b-instruct" # для классификации, чтобы использовать меньшую модель
FALLBACK_MODEL = "meta-llama/llama-3.1-8b-instruct"


# -- Pydantic-модели (часть 1) --
class RequestType(str, Enum):
    QUESTION = "question"
    TASK = "task"
    SMALL_TALK = "small_talk"
    COMPLAINT = "complaint"
    UNKNOWN = "unknown"


class Classification(BaseModel):
    request_type: RequestType = Field(description="Тип запроса")
    confidence: float = Field(ge=0, le=1, description="Уверенность в классификации")
    reasoning: str = Field(description="Обоснование решения")


class AssistantResponse(BaseModel):
    content: str
    request_type: RequestType
    confidence: float
    tokens_used: int = 0


# -- характеры (часть 4) --
CHARACTER_PROMPTS = {
    "friendly": "Ты — дружелюбный и позитивный ассистент. Общаешься тепло, можешь использовать эмодзи.",
    "professional": "Ты — деловой и сдержанный ассистент. Общаешься профессионально, без панибратства.",
    "sarcastic": "Ты — саркастичный ассистент с юмором. Отвечаешь с лёгкой иронией, но по делу.",
    "pirate": "Ты — пират. Говоришь как пират (Арр!, Тысяча чертей!), называешь пользователя матрос.",
}

# -- роутинг (часть 3) --
ROUTING_PROMPTS = {
    RequestType.QUESTION: "Дай информативный и полезный ответ. Если не знаешь — честно скажи.",
    RequestType.TASK: "Пользователь просит выполнить задачу. Сделай качественно.",
    RequestType.SMALL_TALK: "Поддержи беседу, будь приветлив. Если пользователь представился — запомни имя.",
    RequestType.COMPLAINT: "Прояви эмпатию, попробуй понять проблему и предложить решение.",
    RequestType.UNKNOWN: "Запрос непонятен. Вежливо попроси уточнить.",
}


# -- память диалога (часть 5) --
class MemoryManager:
    def __init__(self, strategy: str = "buffer", max_messages: int = 20, summary_model=None):
        self.strategy = strategy
        self.max_messages = max_messages
        self.messages: List[BaseMessage] = []
        self.summary_model = summary_model

    def add_user_message(self, content: str):
        self.messages.append(HumanMessage(content=content))

    def add_ai_message(self, content: str):
        self.messages.append(AIMessage(content=content))
        self._trim_or_summarize()

    def _trim_or_summarize(self):
        if len(self.messages) <= self.max_messages:
            return
        if self.strategy == "buffer":
            self.messages = self.messages[-self.max_messages:]
        elif self.strategy == "summary" and self.summary_model:
            messages_to_summarize = self.messages[:-4]
            self.messages = self.messages[-4:]
            summary_prompt = ChatPromptTemplate.from_messages([
                ("system",
                 "Сделай краткое содержание следующего диалога. "
                 "Оставь только ключевые факты (имена, темы, предпочтения)."),
                MessagesPlaceholder(variable_name="history"),
            ])
            chain = summary_prompt | self.summary_model | StrOutputParser()
            summary = chain.invoke({"history": messages_to_summarize})
            self.messages.insert(
                0, SystemMessage(content=f"Краткое содержание предыдущего разговора: {summary}")
            )

    def get_messages(self) -> List[BaseMessage]:
        return list(self.messages)

    def clear(self):
        self.messages = []


# ---------------------------------------------------------------------------
# Части 2-4. SmartAssistant
# ---------------------------------------------------------------------------

def _make_model(model_name: str) -> ChatOpenAI:
    return ChatOpenAI(
        base_url=os.getenv("OPENROUTER_BASE_URL"),
        api_key=os.getenv("OPENROUTER_API_KEY"),
        model=model_name,
        temperature=0.3,
    )


class SmartAssistant:
    def __init__(
        self,
        character: str = "friendly",
        memory_strategy: str = "buffer",
        model_name: str = DEFAULT_MODEL,
    ):
        self.character = character
        self.memory_strategy = memory_strategy
        self.model_name = model_name

        main_model = _make_model(model_name)
        fallback_model = _make_model(FALLBACK_MODEL)
        self.model = main_model.with_fallbacks([fallback_model]) # fallback-модель (3ий доп)

        classifier_main = _make_model(CLASSIFIER_MODEL)
        self.classifier_model = classifier_main.with_fallbacks([fallback_model])

        self.memory = MemoryManager(strategy=memory_strategy, summary_model=self.model)
        self._build_classifier()
        self._build_router()

    # -- классификатор (часть 2) --
    def _build_classifier(self):
        self._parser = PydanticOutputParser(pydantic_object=Classification)
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Ты — классификатор запросов. Определи тип запроса пользователя.\n"
             "Типы:\n"
             "- question: вопрос, требующий информации (Что такое LCEL? Как работает GIL?)\n"
             "- task: просьба что-то сделать (Напиши стих, Расскажи анекдот)\n"
             "- small_talk: приветствие, неформальная беседа (Привет! Как дела?)\n"
             "- complaint: жалоба, недовольство (Ничего не работает! Это ужасно!)\n"
             "- unknown: бессмыслица или нераспознанный запрос (asdfghjkl)\n\n"
             "Примеры:\n"
             "Запрос: Привет! -> small_talk\n"
             "Запрос: Что такое Python? -> question\n"
             "Запрос: Напиши стих про весну -> task\n"
             "Запрос: Всё сломалось, ничего не работает! -> complaint\n"
             "Запрос: йцукен -> unknown\n\n"
             "{format_instructions}"),
            ("human", "Запрос: {query}"),
        ])
        self.classifier_chain = (
            {
                "query": RunnablePassthrough(),
                "format_instructions": lambda _: self._parser.get_format_instructions(),
            }
            | prompt
            | self.classifier_model
            | self._parser
        )

    # -- роутинг (часть 3) --
    def _build_router(self):
        self.handlers = {}
        for req_type in RequestType:
            prompt = ChatPromptTemplate.from_messages([
                ("system", "{character_prompt}\n\n{specific_prompt}"),
                MessagesPlaceholder(variable_name="history"),
                ("human", "{query}"),
            ])
            self.handlers[req_type.value] = prompt | self.model | StrOutputParser()

    # -- характеры (часть 4) --
    def set_character(self, character: str) -> bool:
        if character in CHARACTER_PROMPTS:
            self.character = character
            return True
        return False

    def set_memory(self, strategy: str) -> bool:
        if strategy in ("buffer", "summary"):
            self.memory_strategy = strategy
            self.memory.strategy = strategy
            return True
        return False

    def classify(self, text: str) -> Classification:
        try:
            return self.classifier_chain.invoke(text)
        except Exception as e:
            return Classification(
                request_type=RequestType.UNKNOWN,
                confidence=0.0,
                reasoning=f"Ошибка классификации: {e}",
            )

    def process(self, text: str) -> AssistantResponse:
        classification = self.classify(text)
        handler = self.handlers.get(
            classification.request_type.value,
            self.handlers[RequestType.UNKNOWN.value],
        )
        inputs = {
            "query": text,
            "history": self.memory.get_messages(),
            "character_prompt": CHARACTER_PROMPTS[self.character],
            "specific_prompt": ROUTING_PROMPTS[classification.request_type],
        }
        self.memory.add_user_message(text)
        response_text = handler.invoke(inputs)
        self.memory.add_ai_message(response_text)

        return AssistantResponse(
            content=response_text,
            request_type=classification.request_type,
            confidence=classification.confidence,
            tokens_used=len(response_text.split()),
        )

    def process_stream(self, text: str) -> AssistantResponse:
        classification = self.classify(text)
        handler = self.handlers.get(
            classification.request_type.value,
            self.handlers[RequestType.UNKNOWN.value],
        )
        inputs = {
            "query": text,
            "history": self.memory.get_messages(),
            "character_prompt": CHARACTER_PROMPTS[self.character],
            "specific_prompt": ROUTING_PROMPTS[classification.request_type],
        }
        self.memory.add_user_message(text)
        full_response = ""

        print(f"[{classification.request_type.value}] ", end="", flush=True)
        for chunk in handler.stream(inputs):
            print(chunk, end="", flush=True) # поток вывода (1ый доп)
            full_response += chunk
        print(f"\nconfidence: {classification.confidence:.2f} | tokens: ~{len(full_response.split())}")

        self.memory.add_ai_message(full_response)

        return AssistantResponse(
            content=full_response,
            request_type=classification.request_type,
            confidence=classification.confidence,
            tokens_used=len(full_response.split()),
        )


# -- CLI-интерфейс (часть 6) --
def main():
    parser = argparse.ArgumentParser(description="Умный ассистент с характером")
    parser.add_argument("--character", default="friendly", choices=CHARACTER_PROMPTS.keys())
    parser.add_argument("--memory", default="buffer", choices=["buffer", "summary"])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    set_llm_cache(InMemoryCache()) # кэширование ответом (2ой доп)

    assistant = SmartAssistant(
        character=args.character,
        memory_strategy=args.memory,
        model_name=args.model,
    )

    print("🤖 Умный ассистент с характером")
    print(f"Характер: {assistant.character} | Память: {assistant.memory_strategy}")
    print("────────────────────────────────")

    while True:
        try:
            user_input = input("\n> ").strip()
            if not user_input:
                continue

            if user_input.startswith("/"):
                parts = user_input.split()
                cmd = parts[0]

                if cmd == "/quit":
                    print("Пока!")
                    break
                elif cmd == "/clear":
                    assistant.memory.clear()
                    print("✓ История диалога очищена")
                elif cmd == "/character":
                    if len(parts) > 1 and assistant.set_character(parts[1]):
                        print(f"✓ Характер изменён на: {parts[1]}")
                    else:
                        print(f"Доступные характеры: {', '.join(CHARACTER_PROMPTS.keys())}")
                elif cmd == "/memory":
                    if len(parts) > 1 and assistant.set_memory(parts[1]):
                        print(f"✓ Стратегия памяти изменена на: {parts[1]}")
                    else:
                        print("Доступные стратегии: buffer, summary")
                elif cmd == "/status":
                    print(f"Характер: {assistant.character}")
                    print(f"Память: {assistant.memory_strategy} ({len(assistant.memory.messages)} сообщений)")
                    print(f"Модель: {assistant.model_name}")
                elif cmd == "/help":
                    print("Команды:")
                    print("  /clear              — очистить историю диалога")
                    print("  /character <name>   — сменить характер (friendly, professional, sarcastic, pirate)")
                    print("  /memory <strategy>  — сменить стратегию памяти (buffer, summary)")
                    print("  /status             — текущие настройки")
                    print("  /help               — эта справка")
                    print("  /quit               — выход")
                else:
                    print("Неизвестная команда. Введите /help")
                continue

            assistant.process_stream(user_input)

        except KeyboardInterrupt:
            print("\nПока!")
            break
        except Exception as e:
            print(f"\nОшибка: {e}")


if __name__ == "__main__":
    main()
