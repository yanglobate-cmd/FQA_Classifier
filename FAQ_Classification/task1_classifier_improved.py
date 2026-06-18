#!/usr/bin/env python3
"""
客服 FAQ 自动分类脚本（改进版）

特性：
- API Key 从环境变量读取，避免泄露
- 支持 llm / mock 两种模式，便于本地评估与 CI
- 使用 system prompt + 明确标签定义 + 决策优先级
- 对模型输出做标签归一化和兜底
- OpenAI 调用带超时、重试和错误降级
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - allow mock mode without openai installed
    OpenAI = None  # type: ignore

MODEL = os.getenv("LLM_MODEL", "qwen-max")
CATEGORIES = ["退款退货", "物流查询", "账号问题", "商品咨询", "投诉建议", "其他"]
CATEGORY_SET = set(CATEGORIES)

SYSTEM_PROMPT = """你是客服 FAQ 自动分类助手。你的任务是把用户问题分到且只分到一个客服组。
必须严格从以下标签中选择一个：退款退货、物流查询、账号问题、商品咨询、投诉建议、其他。
只输出标签名称，不要输出解释、标点、JSON 或多余文本。"""

USER_PROMPT_TEMPLATE = """请按下面的标签定义和判定规则分类。

标签定义：
1. 退款退货：要求退款、退货、换货，或咨询退款/退货/换货进度、规则、费用、取消等。
2. 物流查询：询问包裹位置、配送状态、快递信息、签收异常、改地址、放错柜等。
3. 账号问题：登录、密码、账号安全、冻结、绑定手机号、异地登录等。
4. 商品咨询：商品信息、规格、材质、库存、价格、尺码、功能、适用限制等。
5. 投诉建议：对服务或商品质量表达不满、投诉、举报，或提出功能/服务建议。
6. 其他：闲聊、感谢、无意义内容，或无法归类的问题。

判定规则：
- 只能输出一个标签。
- 混合诉求以主要诉求为准；若明确询问“退款/退货/换货”的事，即使顺带提到物流，也归为“退款退货”。
- “退款进度查询”归为“退款退货”，不要归为“物流查询”。
- 明确抱怨流程、客服、质量、服务，或出现“投诉/举报/建议/太差/破质量/太麻烦”等强不满表达，归为“投诉建议”。
- 纯辱骂、问候、感谢、标点符号等没有业务诉求的内容，归为“其他”。

用户问题：{question}

输出："""


class ClassificationError(RuntimeError):
    """Raised when classification cannot be completed."""


@dataclass(frozen=True)
class ClassificationResult:
    id: Any
    question: str
    predicted_category: str
    mode: str


def build_messages(question: str) -> list[dict[str, str]]:
    safe_question = str(question).strip()
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(question=safe_question)},
    ]


def normalize_category(raw: str) -> str:
    """Normalize LLM output to one of the allowed labels."""
    text = (raw or "").strip()
    text = text.strip("`'\"，。,.：:；;！! ")
    if text in CATEGORY_SET:
        return text
    for cat in CATEGORIES:
        if cat in text:
            return cat
    return "其他"

def baseline_mock(question: str) -> str:
    """A deliberately simple simulation of the old prompt behavior.

    It uses broad keyword matching without boundary rules for complaints or mixed intent,
    which is why it confuses several ambiguous cases.
    """
    q = str(question or "").strip()
    if not q or set(q) <= set("？?。.!！,， "):
        return "其他"
    if any(k in q for k in ("退款", "退货", "换货", "退掉", "七天无理由", "退的", "只退")):
        return "退款退货"
    if any(k in q for k in ("快递", "物流", "包裹", "配送", "派送", "签收", "快递柜", "地址", "没收到")):
        return "物流查询"
    if any(k in q for k in ("密码", "账号", "登录", "手机号", "绑定", "冻结", "异地登录")):
        return "账号问题"
    if any(k in q for k in ("商品", "耳机", "降噪", "鞋", "码", "手机壳", "硅胶", "塑料", "真皮", "充电宝", "飞机", "支持")):
        return "商品咨询"
    if any(k in q for k in ("投诉", "举报", "建议", "态度", "质量", "坏了")):
        return "投诉建议"
    return "其他"

def classify_question_mock(question: str) -> str:
    """Deterministic local classifier for tests/CI.

    This mirrors the improved decision rules and does not call any external API.
    """
    q = str(question or "").strip()
    if not q or re.fullmatch(r"[？?。.!！,，\s]+", q):
        return "其他"

    other_keywords = ("谢谢", "好的", "嗯嗯", "你好", "您好")
    if len(q) <= 6 and any(k in q for k in other_keywords):
        return "其他"

    complaint_keywords = (
        "投诉", "举报", "建议", "态度太差", "服务太差", "太差", "破质量",
        "质量有问题", "坏了", "太麻烦", "搞不懂", "不满", "差评",
    )
    # 强投诉优先；但“退款什么时候到账”这类不是投诉。
    if any(k in q for k in complaint_keywords):
        return "投诉建议"

    refund_keywords = ("退款", "退货", "换货", "退掉", "退回", "钱什么时候", "到账", "七天无理由", "退的", "只退")
    if any(k in q for k in refund_keywords):
        return "退款退货"

    logistics_keywords = (
        "快递", "物流", "包裹", "配送", "派送", "签收", "快递柜", "寄错", "地址", "没收到", "到哪", "没更新",
    )
    if any(k in q for k in logistics_keywords):
        return "物流查询"

    account_keywords = ("密码", "账号", "账户", "登录", "登陆", "手机号", "绑定", "冻结", "锁", "异地登录", "安全")
    if any(k in q for k in account_keywords):
        return "账号问题"

    product_keywords = (
        "商品", "耳机", "降噪", "尺码", "42码", "手机壳", "硅胶", "塑料", "真皮", "充电宝", "飞机", "有", "支持", "材质", "库存", "价格", "颜色",
    )
    if any(k in q for k in product_keywords):
        return "商品咨询"

    return "其他"


def classify_question_llm(question: str, *, max_retries: int = 2, timeout: float = 20.0) -> str:
    if OpenAI is None:
        raise ClassificationError("openai package is not installed; use --mode mock")
    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip().strip('"').strip("'")
    if not api_key:
        raise ClassificationError("API_KEY is not set; use --mode mock or set the env var")

    client = OpenAI(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=build_messages(question),
                temperature=0,
                max_tokens=8,
            )
            return normalize_category(response.choices[0].message.content or "")
        except Exception as exc:  # pragma: no cover - API dependent
            last_error = exc
            if attempt < max_retries:
                time.sleep(0.8 * (2**attempt))
            else:
                break
    raise ClassificationError(f"LLM classification failed after retries: {last_error}")


def classify_question(question: str, mode: str = "mock") -> str:
    if mode == "mock":
        return classify_question_mock(question)
    if mode == "llm":
        return classify_question_llm(question)
    raise ValueError("mode must be 'mock' or 'llm'")


def load_json_array(path: str | Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("input JSON must be an array")
    return data


def batch_classify(input_file: str | Path, output_file: str | Path, mode: str = "mock") -> list[dict[str, Any]]:
    questions = load_json_array(input_file)
    results: list[dict[str, Any]] = []

    for index, item in enumerate(questions, start=1):
        if not isinstance(item, dict) or "question" not in item:
            raise ValueError(f"item #{index} must be an object with a 'question' field")
        question = str(item["question"])
        predicted = normalize_category(classify_question(question, mode=mode))
        results.append(
            {
                "id": item.get("id", index),
                "question": question,
                "predicted_category": predicted,
                "mode": mode,
            }
        )

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    return results


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="客服 FAQ 自动分类")
    parser.add_argument("input_file", help="输入 JSON 文件，数组元素需包含 question 字段")
    parser.add_argument("output_file", help="输出 JSON 文件")
    parser.add_argument("--mode", choices=["mock", "llm"], default=os.getenv("CLASSIFIER_MODE", "mock"))
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        results = batch_classify(args.input_file, args.output_file, mode=args.mode)
    except Exception as exc:
        print(f"分类失败: {exc}", file=sys.stderr)
        return 1

    print(f"分类完成，共处理 {len(results)} 条问题，模式：{args.mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
