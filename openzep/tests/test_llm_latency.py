#!/usr/bin/env python
"""
LLM延迟测试脚本
测量SiliconFlow和阿里百炼的实际响应时间，帮助决定是否更换提供商

运行方式:
    conda activate openzep-py312
    cd openzep && python tests/test_llm_latency.py
"""

import asyncio
import time
import statistics
import sys
import os
from datetime import datetime

# 添加父目录到路径以便导入模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 加载配置
from config import settings
from engine.compat_openai_client import CompatOpenAIGenericClient
from graphiti_core.llm_client.config import LLMConfig


def print_header(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def print_result(name: str, times: list[float], total_tokens: int = 0):
    if not times:
        print(f"{name}: 无数据")
        return

    avg = statistics.mean(times)
    min_t = min(times)
    max_t = max(times)
    median = statistics.median(times)
    std = statistics.stdev(times) if len(times) > 1 else 0

    print(f"\n{name} 统计:")
    print(f"  调用次数: {len(times)}")
    print(f"  平均延迟: {avg:.2f}秒")
    print(f"  最小延迟: {min_t:.2f}秒")
    print(f"  最大延迟: {max_t:.2f}秒")
    print(f"  中位数:   {median:.2f}秒")
    print(f"  标准差:   {std:.2f}秒")
    if total_tokens > 0:
        print(f"  总Token:  {total_tokens}")
        print(f"  Token/秒: {total_tokens / sum(times):.2f}")


async def test_single_call(client: CompatOpenAIGenericClient, prompt: str, call_num: int) -> float:
    """单次LLM调用测试"""
    from graphiti_core.prompts.models import Message

    start = time.time()
    try:
        response = await client._generate_response(
            messages=[Message(role="user", content=prompt)],
            max_tokens=500,
        )
        elapsed = time.time() - start
        print(f"  [{call_num}] 成功: {elapsed:.2f}秒")
        return elapsed
    except Exception as e:
        elapsed = time.time() - start
        print(f"  [{call_num}] 失败: {elapsed:.2f}秒 - {type(e).__name__}: {str(e)[:50]}")
        return elapsed


async def test_provider(provider_name: str, config: LLMConfig, test_prompts: list[str]):
    """测试单个LLM提供商"""
    print_header(f"测试提供商: {provider_name}")
    print(f"模型: {config.model}")
    print(f"API地址: {config.base_url}")

    client = CompatOpenAIGenericClient(config)

    # 测试1: 简单短prompt
    print("\n[测试1] 简单短prompt (~50字)")
    short_times = []
    for i, prompt in enumerate(test_prompts[:3]):
        t = await test_single_call(client, prompt, i + 1)
        short_times.append(t)
        await asyncio.sleep(1)  # 避免rate limit

    print_result("短prompt", short_times)

    # 测试2: 中等长度prompt (~500字)
    print("\n[测试2] 中等长度prompt (~500字)")
    medium_prompt = """
请分析以下文本中的关键实体和关系：

文本内容：
小明是一名软件工程师，他在北京工作。他的同事小红是一名设计师。
他们一起开发了一个名为"智慧城市"的项目。该项目于2023年启动，
目标是改善城市交通和环境问题。小明负责后端开发，小红负责前端设计。

请提取以下信息：
1. 人物实体及其属性
2. 项目实体及其属性
3. 人物与项目之间的关系
4. 人物之间的关系

以JSON格式返回结果。
"""
    medium_times = []
    for i in range(3):
        t = await test_single_call(client, medium_prompt, i + 1)
        medium_times.append(t)
        await asyncio.sleep(2)  # 中等prompt需要更长间隔

    print_result("中等prompt", medium_times)

    # 测试3: 连续5次快速调用（检测隐式排队）
    print("\n[测试3] 连续5次快速调用（检测排队延迟）")
    quick_prompt = "请用一句话回答：什么是知识图谱？"
    quick_times = []
    for i in range(5):
        t = await test_single_call(client, quick_prompt, i + 1)
        quick_times.append(t)
        # 不添加延迟，测试是否有隐式排队

    print_result("快速连续调用", quick_times)

    # 分析排队趋势
    if len(quick_times) >= 3:
        trend = quick_times[-1] - quick_times[0]
        if trend > 2:
            print(f"\n⚠️ 检测到延迟上升趋势: {quick_times[0]:.2f}秒 → {quick_times[-1]:.2f}秒 (+{trend:.2f}秒)")
            print("   可能存在隐式rate limit排队")
        else:
            print(f"\n✓ 无明显延迟上升趋势")

    return {
        "provider": provider_name,
        "model": config.model,
        "short_avg": statistics.mean(short_times) if short_times else 0,
        "medium_avg": statistics.mean(medium_times) if medium_times else 0,
        "quick_avg": statistics.mean(quick_times) if quick_times else 0,
        "quick_trend": trend if len(quick_times) >= 3 else 0,
    }


async def main():
    print_header("LLM延迟测试")
    print(f"测试时间: {datetime.now().isoformat()}")

    # 测试prompt
    test_prompts = [
        "请用一句话回答：什么是人工智能？",
        "请用一句话回答：什么是机器学习？",
        "请用一句话回答：什么是深度学习？",
    ]

    results = []

    # 测试SiliconFlow (当前配置)
    siliconflow_config = LLMConfig(
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        base_url=settings.llm_base_url,
    )
    result1 = await test_provider("SiliconFlow", siliconflow_config, test_prompts)
    results.append(result1)

    # 如果配置了阿里百炼（可选测试）
    aliyun_api_key = settings.llm_api_key  # 可以用相同key或单独配置
    aliyun_base_url = "https://coding.dashscope.aliyuncs.com/v1"
    aliyun_model = "qwen-plus"  # 阿里百炼模型

    print("\n" + "="*60)
    print("  可选: 测试阿里百炼（如果API Key可用）")
    print("="*60)

    # 尝试阿里百炼（使用相同API key，可能不适用）
    # 注意：实际需要单独的阿里百炼API key
    try:
        aliyun_config = LLMConfig(
            api_key=aliyun_api_key,
            model=aliyun_model,
            base_url=aliyun_base_url,
        )
        result2 = await test_provider("阿里百炼", aliyun_config, test_prompts)
        results.append(result2)
    except Exception as e:
        print(f"\n阿里百炼测试失败: {e}")
        print("（可能需要单独的阿里百炼API Key）")

    # 总结对比
    print_header("测试结果对比")
    print(f"\n{'提供商':<15} {'模型':<25} {'短prompt':<12} {'中prompt':<12} {'快速调用':<12} {'排队趋势':<12}")
    print("-" * 85)
    for r in results:
        print(f"{r['provider']:<15} {r['model']:<25} {r['short_avg']:.2f}秒      {r['medium_avg']:.2f}秒      {r['quick_avg']:.2f}秒      {r['quick_trend']:+.2f}秒")

    # 建议
    print_header("建议")
    if results:
        siliconflow = results[0]
        if siliconflow['medium_avg'] > 30:
            print(f"\n⚠️ SiliconFlow中等prompt平均延迟 {siliconflow['medium_avg']:.2f}秒 > 30秒")
            print("   建议考虑更换LLM提供商或增加超时阈值")
        elif siliconflow['quick_trend'] > 5:
            print(f"\n⚠️ SiliconFlow连续调用延迟上升趋势明显 (+{siliconflow['quick_trend']:.2f}秒)")
            print("   建议添加请求间延迟以规避隐式rate limit")
        else:
            print(f"\n✓ SiliconFlow响应时间正常")
            print("   当前超时配置应该足够")

    print("\n测试完成。")


if __name__ == "__main__":
    asyncio.run(main())