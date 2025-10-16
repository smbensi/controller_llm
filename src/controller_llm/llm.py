from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


class LLMError(RuntimeError):
    """Raised when the local LLM client cannot produce a response."""


@dataclass(slots=True)
class LLMConfig:
    model_path: Path
    n_ctx: int = 2048
    temperature: float = 0.2
    top_p: float = 0.9
    max_new_tokens: int = 256
    n_gpu_layers: int = -1  # `-1` uses all available GPU layers
    use_mmap: bool = True
    use_mlock: bool = False
    verbose: bool = False

    def resolved_path(self) -> Path:
        return self.model_path.expanduser().resolve()


class LlamaCppClient:
    """Thin wrapper around llama-cpp-python for local inference."""

    def __init__(self, config: LLMConfig):
        self._config = config
        self._llm = None

    def _ensure_loaded(self) -> None:
        if self._llm is not None:
            return
        try:
            from llama_cpp import Llama  # type: ignore
        except ImportError as exc:  # pragma: no cover - import guard
            raise LLMError(
                "llama-cpp-python is not installed. Install requirements and place a GGUF model on disk."
            ) from exc

        model_path = self._config.resolved_path()
        if not model_path.exists():
            raise LLMError(f"Model file not found at {model_path}")

        self._llm = Llama(
            model_path=str(model_path),
            n_ctx=self._config.n_ctx,
            temperature=self._config.temperature,
            top_p=self._config.top_p,
            n_gpu_layers=self._config.n_gpu_layers,
            use_mmap=self._config.use_mmap,
            use_mlock=self._config.use_mlock,
            verbose=self._config.verbose,
        )

    def generate(self, prompt: str, stop: Optional[Iterable[str]] = None) -> str:
        self._ensure_loaded()
        assert self._llm is not None

        stop_sequences = list(stop or [])
        try:
            response = self._llm.create_completion(
                prompt=prompt,
                max_tokens=self._config.max_new_tokens,
                temperature=self._config.temperature,
                top_p=self._config.top_p,
                stop=stop_sequences or None,
            )
        except Exception as exc:  # pragma: no cover - llama runtime guard
            raise LLMError(f"Failed to generate completion: {exc}") from exc

        choices = response.get("choices")
        if not choices:
            raise LLMError("LLM returned no choices")

        text = choices[0].get("text", "")
        if not isinstance(text, str):
            raise LLMError("Unexpected LLM response format: missing text")
        return text.strip()
