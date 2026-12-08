from typing import Any, Protocol, runtime_checkable

from langchain_openai import ChatOpenAI


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal port workflows and graph nodes depend on.

    Implementations are LangChain chat models (or compatible fakes in
    tests): they must support ``ainvoke`` and ``bind`` (used for
    schema-constrained generation) and return responses carrying
    ``content`` and, where the provider reports it, token usage.
    """

    async def ainvoke(self, input: Any, **kwargs: Any) -> Any: ...

    def bind(self, **kwargs: Any) -> Any: ...


def build_openai_compatible_model(
    *,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    timeout: float,
) -> ChatOpenAI:
    """Build a chat model for any OpenAI-compatible endpoint.

    Works unchanged for llama.cpp, Ollama, vLLM, and hosted
    OpenAI/Azure/OpenRouter-style endpoints — only the endpoint,
    credential, and model alias in settings differ.
    """
    return ChatOpenAI(
        base_url=base_url,
        api_key=api_key,
        model=model,
        temperature=temperature,
        timeout=timeout,
    )
