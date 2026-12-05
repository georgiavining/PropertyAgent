"""
LLM client — routes calls to the right backend based on model string prefix.

  "local:qwen2.5:7b"       → Ollama at configured endpoint
  "claude-*"               → Anthropic API
  "gpt-*"                  → OpenAI API (if you add it later)

Every call raises LLMTruncatedError when the reply hit max_tokens, so a
cut-off reply is never parsed as if it were complete.

Usage:
    client = LLMClient(config)
    text = client.extract(prompt, model="claude-haiku-4-5-20251001")
    text = client.reason(prompt, model="claude-sonnet-4-6", system="...")
"""

import os
import logging
import anthropic
import openai   # used for Ollama's OpenAI-compatible endpoint

logger = logging.getLogger(__name__)

NARRATIVE_MAX_TOKENS = 4000


class LLMTruncatedError(Exception):
    """The model stopped because it hit max_tokens: the text is incomplete."""

    def __init__(self, model: str, max_tokens: int, partial_text: str,
                 output_tokens: int | None = None):
        self.model = model
        self.max_tokens = max_tokens
        self.partial_text = partial_text or ""
        self.output_tokens = output_tokens
        super().__init__(
            f"response truncated: {model} hit max_tokens={max_tokens} "
            f"(output_tokens={output_tokens}, {len(self.partial_text)} chars)"
        )


class LLMRefusalError(Exception):
    """The model declined the request (stop_reason 'refusal')."""

    def __init__(self, model: str, category: str | None = None):
        self.model = model
        self.category = category
        super().__init__(f"{model} refused the request (category={category})")


class LLMClient:
    def __init__(self, config):
        self.config = config

        # Anthropic client
        self._anthropic = anthropic.Anthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY", "")
        )

        # Local Ollama client (OpenAI-compatible)
        self._local = openai.OpenAI(
            base_url=config.llm.classification_endpoint,
            api_key="ollama"   # required but ignored by Ollama
        )

    def extract(self, prompt: str, model: str) -> str:
        """
        Extraction call — low temperature, expects JSON back.
        """
        return self._call(
            prompt=prompt,
            model=model,
            system="You are a precise data extraction assistant. Return only valid JSON.",
            temperature=0.1,
            max_tokens=8000,
        )

    def classify(self, prompt: str, model: str) -> str:
        """
        Classification call — very low temperature, binary/categorical output.
        """
        return self._call(
            prompt=prompt,
            model=model,
            system="Classify the property as instructed. Return only valid JSON.",
            temperature=0.0,
            max_tokens=200,
        )

    def reason(self, prompt: str, model: str, system: str = "",
               max_tokens: int = NARRATIVE_MAX_TOKENS) -> str:
        """
        Reasoning/narrative call — slightly higher temperature for fluency.
        Raises LLMTruncatedError if the reply hits max_tokens.
        """
        return self._call(
            prompt=prompt,
            model=model,
            system=system,
            temperature=0.3,
            max_tokens=max_tokens,
        )

    def _call(
        self,
        prompt: str,
        model: str,
        system: str = "",
        temperature: float = 0.1,
        max_tokens: int = 1000,
    ) -> str:
        if model.startswith("local:"):
            return self._call_local(prompt, model[6:], system, temperature, max_tokens)
        elif model.startswith("claude-"):
            return self._call_anthropic(prompt, model, system, temperature, max_tokens)
        else:
            raise ValueError(f"Unknown model prefix: {model}")

    def _call_anthropic(
        self, prompt, model, system, temperature, max_tokens
    ) -> str:
        messages = [{"role": "user", "content": prompt}]
        kwargs = {
            "model":      model,
            "max_tokens": max_tokens,
            "messages":   messages,
        }
        if system:
            kwargs["system"] = system

        logger.debug(f"[llm] Anthropic call: {model} ({len(prompt)} chars)")
        response = self._anthropic.messages.create(**kwargs)
        # Join every text block: content[0] is not always the text
        text = "".join(
            getattr(b, "text", "") for b in response.content
            if getattr(b, "type", None) == "text"
        )
        stop = getattr(response, "stop_reason", None)
        if stop == "max_tokens":
            usage = getattr(response, "usage", None)
            raise LLMTruncatedError(
                model, max_tokens, text, getattr(usage, "output_tokens", None)
            )
        if stop == "refusal":
            details = getattr(response, "stop_details", None)
            raise LLMRefusalError(model, getattr(details, "category", None))
        return text

    def _call_local(
        self, prompt, model, system, temperature, max_tokens
    ) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        logger.debug(f"[llm] Local call: {model} ({len(prompt)} chars)")
        response = self._local.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        choice = response.choices[0]
        text = choice.message.content or ""
        if getattr(choice, "finish_reason", None) == "length":
            usage = getattr(response, "usage", None)
            raise LLMTruncatedError(
                f"local:{model}", max_tokens, text,
                getattr(usage, "completion_tokens", None),
            )
        return text
