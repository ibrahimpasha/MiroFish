"""
LLM客户端封装
统一使用OpenAI格式调用
"""

import json
import re
from typing import Optional, Dict, Any, List
from openai import OpenAI

from ..config import Config


class LLMClient:
    """LLM客户端"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None
    ):
        self.api_key = api_key or Config.LLM_API_KEY
        self.base_url = base_url or Config.LLM_BASE_URL
        self.model = model or Config.LLM_MODEL_NAME

        if not self.api_key:
            raise ValueError("LLM_API_KEY 未配置")

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )

    @staticmethod
    def _strip_thinking(content: str) -> str:
        """Remove thinking blocks from models like Qwen 3.5, MiniMax M2.5.

        Handles both closed <think>...</think> and unclosed <think>... tags
        (which happen when max_tokens truncates the response mid-thought).
        """
        # Closed thinking blocks
        content = re.sub(r'<think>[\s\S]*?</think>', '', content)
        # Unclosed thinking block (truncated response) — strip to end
        content = re.sub(r'<think>[\s\S]*$', '', content)
        return content.strip()

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        response_format: Optional[Dict] = None
    ) -> str:
        """
        发送聊天请求

        Args:
            messages: 消息列表
            temperature: 温度参数
            max_tokens: 最大token数
            response_format: 响应格式（如JSON模式）

        Returns:
            模型响应文本
        """
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        if response_format:
            kwargs["response_format"] = response_format

        response = self.client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content
        return self._strip_thinking(content)

    def chat_json(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int = 4096
    ) -> Dict[str, Any]:
        """
        发送聊天请求并返回JSON

        Args:
            messages: 消息列表
            temperature: 温度参数
            max_tokens: 最大token数

        Returns:
            解析后的JSON对象
        """
        # Add JSON instruction to system prompt for providers that don't support response_format
        json_messages = list(messages)
        if json_messages and json_messages[0]["role"] == "system":
            json_messages[0] = {
                "role": "system",
                "content": json_messages[0]["content"] + "\n\nIMPORTANT: You MUST respond with valid JSON only. No markdown, no explanation, just the JSON object."
            }
        else:
            json_messages.insert(0, {
                "role": "system",
                "content": "You MUST respond with valid JSON only. No markdown, no explanation, just the JSON object."
            })

        # Thinking models (Qwen 3.5 etc.) can burn tokens on chain-of-thought,
        # so give extra headroom to ensure the JSON isn't truncated.
        effective_max_tokens = max(max_tokens, 8192)

        # Try response_format first, fall back to prompt-only for incompatible providers
        try:
            response_text = self.chat(
                messages=json_messages,
                temperature=temperature,
                max_tokens=effective_max_tokens,
                response_format={"type": "json_object"}
            )
        except Exception:
            response_text = self.chat(
                messages=json_messages,
                temperature=temperature,
                max_tokens=effective_max_tokens,
            )

        return self._extract_json(response_text)

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        """Extract a JSON object from LLM response text.

        Handles markdown code fences, free-text preamble/postamble, and
        thinking-model artifacts.
        """
        # 清理markdown代码块标记
        cleaned = text.strip()
        cleaned = re.sub(r'^```(?:json)?\s*\n?', '', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'\n?```\s*$', '', cleaned)
        cleaned = cleaned.strip()

        # Try direct parse first (fast path)
        try:
            return json.loads(cleaned)
        except (json.JSONDecodeError, ValueError):
            pass

        # Extract the outermost { ... } block (handles thinking preamble/postamble)
        match = re.search(r'\{[\s\S]*\}', cleaned)
        if match:
            try:
                return json.loads(match.group())
            except (json.JSONDecodeError, ValueError):
                pass

        raise ValueError(f"LLM返回的JSON格式无效: {cleaned[:500]}")
