import json
import logging
import re
import asyncio
import time
from typing import get_origin
from typing import Any

import openai
from pydantic import BaseModel

from graphiti_core.llm_client.config import DEFAULT_MAX_TOKENS, ModelSize
from graphiti_core.llm_client.errors import RateLimitError
from graphiti_core.llm_client.openai_generic_client import (
    DEFAULT_MODEL,
    OpenAIGenericClient,
)
from graphiti_core.prompts.models import Message

logger = logging.getLogger(__name__)

_RATE_LIMIT_BASE_DELAY_SECONDS = 5
_RATE_LIMIT_MAX_DELAY_SECONDS = 60
_RATE_LIMIT_MAX_RETRIES = 5

# 应用错误重试参数（JSON解析错误等）
_APP_ERROR_MAX_RETRIES = 2
_APP_ERROR_DELAY_SECONDS = 1

# LLM修复JSON参数
_LLM_FIX_MAX_RETRIES = 2  # LLM修复最大尝试次数
_LLM_FIX_ENABLED = True  # 是否启用LLM修复

# 请求节流参数：规避隐式TPM限制
_MIN_REQUEST_INTERVAL_SECONDS = 0.5  # 最小请求间隔（秒）
_REQUEST_THROTTLE_ENABLED = True  # 是否启用请求节流


class CompatOpenAIGenericClient(OpenAIGenericClient):
    """OpenAI-compatible client with tolerant JSON extraction for loose proxies."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._last_request_time: float = 0.0  # 上次请求时间戳

    def _handle_json_response(self, response: Any) -> tuple[dict[str, Any], int, int]:
        """覆盖父类方法，处理JSON响应解析（带格式修复）"""
        result = response.choices[0].message.content or '{}'

        # 应用JSON格式修复
        fixed_result = self._fix_json_quotes(result)

        # 尝试提取有效JSON
        extracted = self._extract_json_text(fixed_result)
        if extracted:
            result = extracted

        # Extract token usage
        input_tokens = 0
        output_tokens = 0
        if hasattr(response, 'usage') and response.usage:
            input_tokens = getattr(response.usage, 'prompt_tokens', 0) or 0
            output_tokens = getattr(response.usage, 'completion_tokens', 0) or 0

        return json.loads(result), input_tokens, output_tokens

    def _handle_structured_response(self, response: Any) -> tuple[dict[str, Any], int, int]:
        """覆盖父类方法，处理结构化响应解析（带格式修复）"""
        response_object = response.output_text

        # 应用JSON格式修复
        if response_object:
            response_object = self._fix_json_quotes(response_object)

        # Extract token usage
        input_tokens = 0
        output_tokens = 0
        if hasattr(response, 'usage') and response.usage:
            input_tokens = getattr(response.usage, 'input_tokens', 0) or 0
            output_tokens = getattr(response.usage, 'output_tokens', 0) or 0

        if response_object:
            return json.loads(response_object), input_tokens, output_tokens
        elif hasattr(response, 'refusal') and response.refusal:
            from graphiti_core.llm_client.errors import RefusalError
            raise RefusalError(response.refusal)
        else:
            raise Exception(f'Invalid response from LLM: {response}')

    async def _wait_for_throttle(self) -> None:
        """等待请求间隔，避免隐式TPM限制"""
        if not _REQUEST_THROTTLE_ENABLED:
            return

        now = time.time()
        elapsed = now - self._last_request_time
        if elapsed < _MIN_REQUEST_INTERVAL_SECONDS:
            wait_time = _MIN_REQUEST_INTERVAL_SECONDS - elapsed
            logger.debug(
                "Request throttled: waiting %.2fs (elapsed %.2fs, min %.2fs)",
                wait_time,
                elapsed,
                _MIN_REQUEST_INTERVAL_SECONDS,
            )
            await asyncio.sleep(wait_time)

        self._last_request_time = time.time()

    @staticmethod
    def _extract_retry_after_seconds(exc: openai.RateLimitError) -> int | None:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        if not headers:
            return None

        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw is None:
            return None

        try:
            value = int(float(raw))
        except (TypeError, ValueError):
            return None

        return max(value, 0)

    @staticmethod
    def _is_list_field(response_model: type[BaseModel], field_name: str) -> bool:
        field = response_model.model_fields[field_name]
        return get_origin(field.annotation) is list

    @staticmethod
    def _fix_json_quotes(text: str) -> str:
        """
        修复JSON中的常见格式问题：
        1. 将单引号替换为双引号
        2. 处理缺少引号的键名
        3. 处理尾随逗号
        4. 处理缺少逗号的数组元素
        这是针对某些LLM（如SiliconFlow Qwen, MiniMax-M2.5）返回非标准JSON的兼容处理
        """
        import re

        result = text

        # 1. 移除尾随逗号：}, -> }  ], -> ]
        result = re.sub(r',\s*([}\]])', r'\1', result)

        # 2. 替换键名的单引号：'key': -> "key":
        result = re.sub(r"'([^']+)'(\s*):", r'"\1"\2:', result)

        # 3. 替换值的单引号：: 'value' -> : "value"
        # 注意：只处理简单值，不处理包含单引号的字符串
        result = re.sub(r":(\s*)'([^']*)'", r':\1"\2"', result)

        # 4. 修复缺少引号的键名：key: -> "key": (仅对字母开头的键名)
        result = re.sub(r'(\w+)(\s*):', r'"\1"\2:', result)

        # 5. 处理布尔值和null的单引号问题
        result = re.sub(r":(\s*)'(true|false|null)'", r':\1\2', result)
        result = re.sub(r"'(true|false|null)'", r'\1', result)

        # 6. 修复缺少逗号的数组元素：} { -> }, {  ] [ -> ], [
        result = re.sub(r'}\s*\{', '}, {', result)
        result = re.sub(r'\]\s*\[', '], [', result)

        # 7. 移除JSON中可能出现的注释 (// 或 /* */)
        result = re.sub(r'//.*?\n', '\n', result)
        result = re.sub(r'/\*.*?\*/', '', result, flags=re.DOTALL)

        # 8. 处理中文引号问题（全角引号）
        result = result.replace('"', '"').replace('"', '"')
        result = result.replace("'", "'").replace("'", "'")

        return result

    @staticmethod
    def _extract_json_text(raw: str) -> str:
        text = (raw or "").strip()
        if not text:
            return text

        if text.startswith("```"):
            lines = text.splitlines()
            if lines:
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
            if text.lower().startswith("json"):
                text = text[4:].lstrip()

        # 尝试修复常见的JSON引号问题
        text = CompatOpenAIGenericClient._fix_json_quotes(text)

        decoder = json.JSONDecoder()
        for idx, ch in enumerate(text):
            if ch not in "{[":
                continue
            try:
                obj, end = decoder.raw_decode(text[idx:])
                return json.dumps(obj, ensure_ascii=False)
            except json.JSONDecodeError:
                continue

        return text

    async def _fix_json_with_llm(
        self,
        raw_content: str,
        response_model: type[BaseModel] | None = None,
        original_error: str = "",
    ) -> str:
        """
        使用LLM修正不符合JSON规范的内容。

        当原始响应无法解析为JSON时，调用LLM将内容转换为标准JSON格式。

        Args:
            raw_content: 原始LLM响应内容
            response_model: 期望的响应模型（用于提示LLM目标格式）
            original_error: 原始JSON解析错误信息

        Returns:
            修正后的JSON字符串
        """
        if not _LLM_FIX_ENABLED or not raw_content.strip():
            return raw_content

        # 构建修复提示
        target_schema = ""
        if response_model is not None:
            try:
                schema = response_model.model_json_schema()
                target_schema = f"\n\n期望的JSON结构（schema）:\n{json.dumps(schema, ensure_ascii=False, indent=2)}"
            except Exception:
                pass

        fix_prompt = f"""请将以下内容转换为符合JSON规范的内容。

原始内容:
{raw_content[:2000] if len(raw_content) > 2000 else raw_content}
{target_schema}

问题说明: {original_error}

要求:
1. 输出必须是有效的JSON格式
2. 保持原始内容的语义和结构
3. 使用双引号而非单引号
4. 确保所有键名和值都正确引号化
5. 移除markdown代码块标记（如```json）
6. 如果原始内容是纯文本描述，请将其转换为适当的JSON对象格式

请直接输出修正后的JSON内容，不要添加任何解释或说明。"""

        try:
            # 调用LLM进行修复
            response = await self.client.chat.completions.create(
                model=self.model or DEFAULT_MODEL,
                messages=[{"role": "user", "content": fix_prompt}],
                temperature=0.1,  # 低温度以确保稳定输出
                max_tokens=self.max_tokens,
                response_format={"type": "json_object"},
            )

            fixed_content = response.choices[0].message.content or ""
            logger.info(
                "LLM JSON fix applied: original_error=%s, fixed_content_length=%d",
                original_error[:50],
                len(fixed_content),
            )

            # 提取并验证修复后的JSON
            fixed_json = self._extract_json_text(fixed_content)
            if fixed_json:
                # 验证是否可以解析
                try:
                    json.loads(fixed_json)
                    return fixed_json
                except json.JSONDecodeError:
                    logger.warning("LLM fix still produced invalid JSON: %s", fixed_json[:100])
                    return fixed_content

            return fixed_content

        except Exception as e:
            logger.error("LLM JSON fix failed: %s", str(e)[:100])
            return raw_content

    @staticmethod
    def _normalize_payload(
        payload: Any,
        response_model: type[BaseModel] | None,
        messages: list[Message],
    ) -> Any:
        if response_model is None:
            return payload

        field_names = list(response_model.model_fields.keys())
        if len(field_names) == 1:
            field_name = field_names[0]
            expects_list = CompatOpenAIGenericClient._is_list_field(response_model, field_name)

            if isinstance(payload, list):
                payload = {field_name: payload}
            elif expects_list and isinstance(payload, dict):
                if field_name not in payload:
                    payload = {field_name: [payload]}
                elif isinstance(payload[field_name], dict):
                    payload = {**payload, field_name: [payload[field_name]]}

        if (
            response_model.__name__ == "ExtractedEntities"
            and isinstance(payload, dict)
            and isinstance(payload.get("extracted_entities"), list)
        ):
            type_map = CompatOpenAIGenericClient._extract_entity_type_map(messages)
            normalized_entities = []
            for item in payload["extracted_entities"]:
                if not isinstance(item, dict):
                    normalized_entities.append(item)
                    continue

                normalized = dict(item)
                # Handle various name field variations: entity_name, node_name -> name
                if "name" not in normalized:
                    if "entity_name" in normalized:
                        normalized["name"] = normalized.pop("entity_name")
                    elif "node_name" in normalized:
                        normalized["name"] = normalized.pop("node_name")

                if "entity_type_id" not in normalized and "entity_type_name" in normalized:
                    normalized["entity_type_id"] = type_map.get(str(normalized["entity_type_name"]), 0)

                normalized_entities.append(normalized)

            payload["extracted_entities"] = normalized_entities

        # Normalize SummarizedEntities: convert dict {name: summary} to list [{name, summary}]
        if (
            response_model.__name__ == "SummarizedEntities"
            and isinstance(payload, dict)
        ):
            summaries = payload.get("summaries")
            if isinstance(summaries, dict):
                # Convert dict format to list format
                normalized_summaries = []
                for name, summary in summaries.items():
                    normalized_summaries.append({"name": name, "summary": summary})
                payload["summaries"] = normalized_summaries
            elif isinstance(summaries, list):
                # Normalize list items: check if items are dicts with name/summary keys
                normalized_summaries = []
                for item in summaries:
                    if isinstance(item, dict):
                        if "name" not in item:
                            # Item might be {summary: text} or {key: value}
                            keys = list(item.keys())
                            if len(keys) == 1:
                                # Single key dict: treat key as name
                                key = keys[0]
                                normalized_summaries.append({"name": key, "summary": item[key]})
                            elif "summary" in item:
                                # Has summary but no name - skip or use empty name
                                normalized_summaries.append({"name": "", "summary": item["summary"]})
                            else:
                                # Unknown format - try to use as-is
                                normalized_summaries.append(item)
                        else:
                            normalized_summaries.append(item)
                    else:
                        normalized_summaries.append({"name": str(item), "summary": ""})
                payload["summaries"] = normalized_summaries

        return payload

    @staticmethod
    def _extract_entity_type_map(messages: list[Message]) -> dict[str, int]:
        pattern = re.compile(r"<ENTITY TYPES>\s*(.*?)\s*</ENTITY TYPES>", re.DOTALL)
        for message in messages:
            match = pattern.search(message.content)
            if not match:
                continue
            block = match.group(1).strip()
            try:
                data = json.loads(block)
            except json.JSONDecodeError:
                continue

            mapping = {}
            if isinstance(data, list):
                for item in data:
                    if not isinstance(item, dict):
                        continue
                    name = item.get("entity_type_name")
                    entity_type_id = item.get("entity_type_id")
                    if isinstance(name, str) and isinstance(entity_type_id, int):
                        mapping[name] = entity_type_id
            return mapping

        return {}

    async def _generate_response(
        self,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        model_size: ModelSize = ModelSize.medium,
    ) -> dict[str, Any]:
        # 请求节流：等待最小间隔
        await self._wait_for_throttle()

        openai_messages = []
        for message in messages:
            message.content = self._clean_input(message.content)
            if message.role in {"user", "system"}:
                openai_messages.append({"role": message.role, "content": message.content})

        response_format: dict[str, Any] = {"type": "json_object"}
        if response_model is not None:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": getattr(response_model, "__name__", "structured_response"),
                    "schema": response_model.model_json_schema(),
                },
            }

        for attempt in range(1, _RATE_LIMIT_MAX_RETRIES + 1):
            try:
                response = await self.client.chat.completions.create(
                    model=self.model or DEFAULT_MODEL,
                    messages=openai_messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    response_format=response_format,  # type: ignore[arg-type]
                )

                raw_content = response.choices[0].message.content or ""
                # Debug log the raw LLM response for troubleshooting
                logger.debug(
                    "LLM raw response (model=%s, response_model=%s): %s",
                    self.model,
                    response_model.__name__ if response_model else "None",
                    raw_content[:500] if len(raw_content) > 500 else raw_content,
                )
                normalized = self._extract_json_text(raw_content)
                if not normalized:
                    raise json.JSONDecodeError("Empty content", raw_content, 0)

                parsed = json.loads(normalized)
                # Debug log the parsed JSON before normalization
                logger.debug(
                    "Parsed JSON before normalization: %s",
                    json.dumps(parsed, ensure_ascii=False)[:500] if parsed else "None",
                )
                result = self._normalize_payload(parsed, response_model, messages)
                # Debug log the result after normalization
                logger.debug(
                    "Result after normalization: %s",
                    json.dumps(result, ensure_ascii=False)[:500] if result else "None",
                )
                return result
            except json.JSONDecodeError as exc:
                # JSON解析错误：先尝试LLM修复，再重试
                logger.warning(
                    "JSON decode error on attempt %s/%s: %s. Raw content: %s",
                    attempt,
                    _RATE_LIMIT_MAX_RETRIES,
                    exc,
                    raw_content[:200] if raw_content else "(empty)",
                )

                # 尝试使用LLM修复JSON
                if _LLM_FIX_ENABLED and attempt < _RATE_LIMIT_MAX_RETRIES:
                    logger.info("Attempting LLM-based JSON fix...")
                    try:
                        fixed_content = await self._fix_json_with_llm(
                            raw_content,
                            response_model,
                            str(exc),
                        )
                        # 验证修复后的内容
                        normalized_fixed = self._extract_json_text(fixed_content)
                        if normalized_fixed:
                            try:
                                parsed_fixed = json.loads(normalized_fixed)
                                result_fixed = self._normalize_payload(parsed_fixed, response_model, messages)
                                logger.info("LLM JSON fix successful on attempt %s", attempt)
                                return result_fixed
                            except (json.JSONDecodeError, Exception) as fix_exc:
                                logger.warning("LLM fix produced invalid result: %s", str(fix_exc)[:50])
                    except Exception as llm_fix_exc:
                        logger.warning("LLM fix attempt failed: %s", str(llm_fix_exc)[:50])

                if attempt >= _RATE_LIMIT_MAX_RETRIES:
                    logger.error("JSON parsing failed after %s attempts (including LLM fix)", attempt)
                    raise
                await asyncio.sleep(_APP_ERROR_DELAY_SECONDS)
            except openai.RateLimitError as exc:
                retry_after = self._extract_retry_after_seconds(exc)
                delay = min(
                    retry_after or (_RATE_LIMIT_BASE_DELAY_SECONDS * (2 ** (attempt - 1))),
                    _RATE_LIMIT_MAX_DELAY_SECONDS,
                )
                if attempt >= _RATE_LIMIT_MAX_RETRIES:
                    logger.error(
                        "LLM rate limit persisted after %s attempts: %s",
                        attempt,
                        exc,
                    )
                    raise RateLimitError from exc

                logger.warning(
                    "LLM rate limited on attempt %s/%s; retrying in %ss",
                    attempt,
                    _RATE_LIMIT_MAX_RETRIES,
                    delay,
                )
                await asyncio.sleep(delay)
            except Exception as exc:
                logger.error("Error in generating LLM response: %s", exc)
                raise

        raise RateLimitError
