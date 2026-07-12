"""
LLM client — routes calls to the right backend based on model string prefix.

  "local:qwen2.5:7b"       → Ollama at configured endpoint
  "claude-*"               → Anthropic API
  "gpt-*"                  → OpenAI API (if you add it later)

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
            max_tokens=2000,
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

    def reason(self, prompt: str, model: str, system: str = "") -> str:
        """
        Reasoning/narrative call — slightly higher temperature for fluency.
        """
        return self._call(
            prompt=prompt,
            model=model,
            system=system,
            temperature=0.3,
            max_tokens=1200,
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
        return response.content[0].text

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
        return response.choices[0].message.content
