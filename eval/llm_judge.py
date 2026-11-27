"""LLM-as-a-Judge 判分器：单次调用同评 Faithfulness / Correctness（Evidence-First 降方差协议）。"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.config import Settings
from app.llm.client import BaseChatClient
from app.observability.traces import estimate_cost_cny

logger = logging.getLogger(__name__)

PROMPT_VERSION = "judge_v1"

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)

_JUDGE_SYSTEM_PROMPT = """你是一名严谨的A股上市公司年报与财务数据评测裁判。请根据 <query>、<gold_answer>、<context> 与 <model_answer> 对模型回答给出客观的 0/1 二值评判。

评判步骤（务必按顺序完成，先摘录原文再打分）：
1. extracted_quotes：从 <context> 中逐字摘录能够支撑（或反驳）<model_answer> 关键事实与数字的原文句子或表格行；若无任何原文支撑，输出空列表 []。
2. faithfulness（忠实度，0 或 1）：
   - 仅对照 <context> 与你摘录的 extracted_quotes 判断，禁止引入外部常识。
   - 1 分：回答中的所有数字、百分比、金额单位、年份和归因结论都能在 <context> 中找到直接依据。
   - 0 分：出现 <context> 未提及的编造数字、错误单位或无原文依据的推断/结论（即使与 <gold_answer> 巧合一致也必须判 0）。
3. correctness（正确率，0 或 1）：
   - 对照 <gold_answer> 判断事实结论与核心数值是否准确、无矛盾。
   - 严格区分金融单位（「元 / 千元 / 万元 / 亿元」）及「% / 个百分点」：单位错位或数量级错误直接判 0；数学上精确等价的单位换算（如 649,350千元 = 649,350,000元）或四舍五入微小差异（≤0.01%）允许判 1。
   - 若核心数值正确但缺失 <gold_answer> 所要求的并列关键要点，判 0。

输出格式硬约束：
- 只输出 1 个合法 JSON 对象，严禁输出 Markdown 代码块标记（如 ```json）或任何额外说明文字。
- 字段必须严格为：
{
  "extracted_quotes": ["原文句1", "原文句2"],
  "faithfulness_reason": "简明说明忠实度判定依据",
  "faithfulness": 0或1整数,
  "correctness_reason": "简明说明正确率判定依据",
  "correctness": 0或1整数
}"""

_RETRY_REMINDER = (
    "你上一次输出未能解析为合规 JSON。请仅输出 1 个合法 JSON 对象，"
    "不要包含 ```json 围栏或任何多余解释，并确保 faithfulness 和 correctness 为整数 0 或 1。"
)


class JudgeVerdict(BaseModel):
    """单题二值 Judge 判分结果与真实 Token/费用核算。"""

    extracted_quotes: list[str] = Field(default_factory=list)
    faithfulness_reason: str = ""
    faithfulness: Literal[0, 1] = 0
    correctness_reason: str = ""
    correctness: Literal[0, 1] = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_cny: float = 0.0
    skipped_reason: str = ""
    parse_error: bool = False
    raw_output: str = ""


def refused_verdict() -> JudgeVerdict:
    """可回答题被管线拒答时：跳过 Judge API 调用（0 费用），直接记双 0。"""
    return JudgeVerdict(
        faithfulness=0,
        correctness=0,
        skipped_reason="refused",
        faithfulness_reason="模型对可回答问题拒答，直接记 0",
        correctness_reason="模型对可回答问题拒答，直接记 0",
    )


class BaseLLMJudge(ABC):
    """判分器抽象基类：评测脚本只依赖此接口，离线测试可注入 Fake 实现。"""

    @abstractmethod
    def judge(self, query: str, gold_answer: str, model_answer: str, contexts: list[str]) -> JudgeVerdict:
        raise NotImplementedError


def _strip_and_parse_json(raw: str) -> dict[str, Any]:
    """清理可能残留的代码围栏并提取最外层 JSON 对象，校验核心字段类型。"""
    cleaned = _CODE_FENCE_RE.sub("", raw.strip()).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("未找到 JSON 大括号边界")
    data = json.loads(cleaned[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("JSON 根节点必须为对象")

    for score_key in ("faithfulness", "correctness"):
        val = data.get(score_key)
        # Python 中 bool 是 int 子类，必须用 type() is int 排除 True/False
        if type(val) is not int or val not in (0, 1):
            raise ValueError(f"{score_key} 必须为整数 0 或 1，实际为 {val!r}")

    quotes = data.get("extracted_quotes", [])
    if not isinstance(quotes, list) or not all(isinstance(q, str) for q in quotes):
        raise ValueError("extracted_quotes 必须为字符串列表")

    return {
        "extracted_quotes": quotes,
        "faithfulness_reason": str(data.get("faithfulness_reason") or ""),
        "faithfulness": data["faithfulness"],
        "correctness_reason": str(data.get("correctness_reason") or ""),
        "correctness": data["correctness"],
    }


def _build_user_prompt(query: str, gold_answer: str, model_answer: str, contexts: list[str]) -> str:
    ctx_body = "\n\n".join(f"[片段 {i}]\n{c}" for i, c in enumerate(contexts, start=1)) or "（无检索上下文）"
    return (
        f"<query>\n{query}\n</query>\n\n"
        f"<gold_answer>\n{gold_answer}\n</gold_answer>\n\n"
        f"<context>\n{ctx_body}\n</context>\n\n"
        f"<model_answer>\n{model_answer}\n</model_answer>"
    )


class DeepSeekLLMJudge(BaseLLMJudge):
    """基于 BaseChatClient 的零温度二值 Judge（解析失败自动重试 1 次）。"""

    def __init__(
        self,
        client: BaseChatClient,
        settings: Settings,
        max_tokens: int = 450,
        temperature: float = 0.0,
    ) -> None:
        self.client = client
        self.settings = settings
        self.max_tokens = max_tokens
        self.temperature = temperature

    def judge(self, query: str, gold_answer: str, model_answer: str, contexts: list[str]) -> JudgeVerdict:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(query, gold_answer, model_answer, contexts)},
        ]
        prompt_tokens = 0
        completion_tokens = 0
        last_raw = ""

        for attempt in range(2):
            res = self.client.chat(messages, max_tokens=self.max_tokens, temperature=self.temperature)
            prompt_tokens += res.prompt_tokens
            completion_tokens += res.completion_tokens
            last_raw = res.text
            try:
                parsed = _strip_and_parse_json(last_raw)
                return JudgeVerdict(
                    **parsed,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    estimated_cost_cny=estimate_cost_cny(self.settings, prompt_tokens, completion_tokens),
                )
            except (ValueError, json.JSONDecodeError) as exc:
                logger.warning("LLM Judge 第 %d 次输出解析失败（%s）", attempt + 1, exc)
                if attempt == 0:
                    messages = [
                        *messages,
                        {"role": "assistant", "content": last_raw},
                        {"role": "user", "content": _RETRY_REMINDER},
                    ]

        # 两次均无法解析时不静默吞错，显式标出 parse_error 供统计与人工排查
        return JudgeVerdict(
            faithfulness=0,
            correctness=0,
            faithfulness_reason="Judge 输出 JSON 解析失败",
            correctness_reason="Judge 输出 JSON 解析失败",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_cny=estimate_cost_cny(self.settings, prompt_tokens, completion_tokens),
            parse_error=True,
            raw_output=last_raw,
        )
