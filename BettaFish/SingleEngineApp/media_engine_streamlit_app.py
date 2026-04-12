"""
Streamlit Web界面
为Media Agent提供友好的Web界面
"""

import os
import sys
import streamlit as st
from datetime import datetime
import json
import locale
import threading
from loguru import logger

# 设置UTF-8编码环境
os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['PYTHONUTF8'] = '1'

# 设置系统编码
try:
    locale.setlocale(locale.LC_ALL, 'en_US.UTF-8')
except locale.Error:
    try:
        locale.setlocale(locale.LC_ALL, 'C.UTF-8')
    except locale.Error:
        pass

# 添加src目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from MediaEngine import DeepSearchAgent, AnspireSearchAgent, Settings
from config import settings
from utils.github_issues import error_with_issue_link
from utils.streamlit_run_recovery import (
    iso_now,
    load_run_state,
    save_run_state,
    should_resume_interrupted_run,
    update_run_state,
)


RUN_STALE_SECONDS = 20
MAX_AUTO_RECOVERY_RETRIES = 2


class RunHeartbeat:
    def __init__(self, output_dir: str, interval_seconds: int = 3):
        self.output_dir = output_dir
        self.interval_seconds = interval_seconds
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self):
        if self.thread and self.thread.is_alive():
            return

        def _run():
            while not self.stop_event.wait(self.interval_seconds):
                update_run_state(self.output_dir, heartbeat_at=iso_now())

        self.thread = threading.Thread(target=_run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1)


def log_research_stage(output_dir: str, stage: str, message: str, **extra):
    payload = {
        "status": "retrying" if extra.get("attempt", 1) > 1 else "running",
        "stage": stage,
        "stage_message": message,
        "heartbeat_at": iso_now(),
        "updated_at": iso_now(),
    }
    payload.update(extra)
    update_run_state(output_dir, **payload)
    logger.info(f"[MediaEngineRun] {stage}: {message}")


def main():
    """主函数"""
    st.set_page_config(
        page_title="Media Agent",
        page_icon="",
        layout="wide"
    )

    st.title("Media Agent")
    st.markdown("具备强大多模态能力的AI代理")
    st.markdown("突破传统文本交流限制，广泛的浏览抖音、快手、小红书的视频、图文、直播")
    st.markdown("使用现代化搜索引擎提供的诸如日历卡、天气卡、股票卡等多模态结构化信息进一步增强能力")

    # 检查URL参数
    try:
        # 尝试使用新版本的query_params
        query_params = st.query_params
        auto_query = query_params.get('query', '')
        auto_search = query_params.get('auto_search', 'false').lower() == 'true'
    except AttributeError:
        # 兼容旧版本
        query_params = st.experimental_get_query_params()
        auto_query = query_params.get('query', [''])[0]
        auto_search = query_params.get('auto_search', ['false'])[0].lower() == 'true'

    # ----- 配置被硬编码 -----
    # 强制使用 Gemini
    model_name = settings.MEDIA_ENGINE_MODEL_NAME or "gemini-2.5-pro"
    # 默认高级配置
    max_reflections = 2
    max_content_length = 20000

    # 简化的研究查询展示区域

    # 如果有自动查询，使用它作为默认值，否则显示占位符
    display_query = auto_query if auto_query else "等待从主页面接收分析内容..."

    # 只读的查询展示区域
    st.text_area(
        "当前查询",
        value=display_query,
        height=100,
        disabled=True,
        help="查询内容由主页面的搜索框控制",
        label_visibility="hidden"
    )

    # 自动搜索逻辑
    start_research = False
    query = auto_query
    recovery_decision = None

    if auto_search and auto_query:
        run_state = load_run_state("media_engine_streamlit_reports")
        recovery_decision = should_resume_interrupted_run(
            auto_query,
            run_state,
            stale_after_seconds=RUN_STALE_SECONDS,
            max_retries=MAX_AUTO_RECOVERY_RETRIES,
        )

        if recovery_decision["resume"]:
            start_research = True
            st.session_state.auto_search_executed = True
            st.session_state.last_auto_query = auto_query
            warning_message = (
                "检测到上一次 Media Agent 会话已中断，正在自动恢复并重试。"
            )
            st.warning(warning_message)
            logger.warning(
                f"[MediaEngineRun] 检测到陈旧会话，自动恢复查询: {auto_query}, "
                f"next_attempt={recovery_decision['next_attempt']}, "
                f"retry_count={recovery_decision['next_retry_count']}"
            )
        elif run_state and run_state.get("query") == auto_query and recovery_decision["reason"] == "run_still_active":
            active_message = (
                "检测到相同查询仍在运行中，已跳过重复启动。"
                f" 当前阶段: {run_state.get('stage_message', run_state.get('stage', '未知'))}"
            )
            st.info(active_message)
            logger.info(f"[MediaEngineRun] {active_message}")
        elif (
            'auto_search_executed' not in st.session_state
            or st.session_state.get('last_auto_query') != auto_query
        ):
            st.session_state.auto_search_executed = True
            st.session_state.last_auto_query = auto_query
            start_research = True
    elif auto_query and not auto_search:
        st.warning("等待搜索启动信号...")

    # 验证配置
    if start_research:
        if not query.strip():
            st.error("请输入研究查询")
            logger.error("请输入研究查询")
            return

        # 由于强制使用Gemini，检查相关的API密钥
        if not settings.MEDIA_ENGINE_API_KEY:
            st.error("请在您的环境变量中设置MEDIA_ENGINE_API_KEY")
            logger.error("请在您的环境变量中设置MEDIA_ENGINE_API_KEY")
            return

        # 自动使用配置文件中的API密钥
        engine_key = settings.MEDIA_ENGINE_API_KEY
        bocha_key = settings.BOCHA_WEB_SEARCH_API_KEY
        ansire_key = settings.ANSPIRE_API_KEY

        # 构建 Settings（pydantic_settings风格，优先大写环境变量）
        if settings.SEARCH_TOOL_TYPE == "BochaAPI":
            if not bocha_key:
                st.error("请在您的环境变量中设置BOCHA_WEB_SEARCH_API_KEY")
                logger.error("请在您的环境变量中设置BOCHA_WEB_SEARCH_API_KEY")
                return
            logger.info("使用Bocha搜索API密钥")
            config = Settings(
                MEDIA_ENGINE_API_KEY=engine_key,
                MEDIA_ENGINE_BASE_URL=settings.MEDIA_ENGINE_BASE_URL,
                MEDIA_ENGINE_MODEL_NAME=model_name,
                SEARCH_TOOL_TYPE="BochaAPI",
                BOCHA_WEB_SEARCH_API_KEY=bocha_key,
                MAX_REFLECTIONS=max_reflections,
                SEARCH_CONTENT_MAX_LENGTH=max_content_length,
                OUTPUT_DIR="media_engine_streamlit_reports",
            )
        elif settings.SEARCH_TOOL_TYPE == "AnspireAPI":
            if not ansire_key:
                st.error("请在您的环境变量中设置ANSPIRE_API_KEY")
                logger.error("请在您的环境变量中设置ANSPIRE_API_KEY")
                return
            logger.info("使用Anspire搜索API密钥")
            config = Settings(
                MEDIA_ENGINE_API_KEY=engine_key,
                MEDIA_ENGINE_BASE_URL=settings.MEDIA_ENGINE_BASE_URL,
                MEDIA_ENGINE_MODEL_NAME=model_name,
                SEARCH_TOOL_TYPE="AnspireAPI",
                ANSPIRE_API_KEY=ansire_key,
                MAX_REFLECTIONS=max_reflections,
                SEARCH_CONTENT_MAX_LENGTH=max_content_length,
                OUTPUT_DIR="media_engine_streamlit_reports",
            )
        else:
            st.error(f"未知的搜索工具类型: {settings.SEARCH_TOOL_TYPE}")
            logger.error(f"未知的搜索工具类型: {settings.SEARCH_TOOL_TYPE}")
            return

        # 执行研究
        execute_research(query, config, recovery_decision=recovery_decision)


def execute_research(query: str, config: Settings, recovery_decision=None):
    """执行研究"""
    heartbeat = RunHeartbeat(config.OUTPUT_DIR)
    try:
        # 创建进度条
        progress_bar = st.progress(0)
        status_text = st.empty()

        attempt = 1
        retry_count = 0
        resume_reason = None
        if recovery_decision and recovery_decision.get("resume"):
            attempt = recovery_decision["next_attempt"]
            retry_count = recovery_decision["next_retry_count"]
            resume_reason = recovery_decision["reason"]

        save_run_state(
            config.OUTPUT_DIR,
            {
                "query": query,
                "status": "retrying" if attempt > 1 else "running",
                "attempt": attempt,
                "retry_count": retry_count,
                "resume_reason": resume_reason,
                "started_at": iso_now(),
                "updated_at": iso_now(),
                "heartbeat_at": iso_now(),
                "stage": "boot",
                "stage_message": "Media Agent 会话已创建",
                "report_path": None,
                "state_path": None,
                "error": None,
            },
        )
        heartbeat.start()

        # 初始化Agent
        status_text.text("正在初始化Agent...")
        log_research_stage(
            config.OUTPUT_DIR,
            "agent_init",
            "正在初始化Agent",
            attempt=attempt,
            retry_count=retry_count,
        )
        if config.SEARCH_TOOL_TYPE == "BochaAPI":
            agent = DeepSearchAgent(config)
        elif config.SEARCH_TOOL_TYPE == "AnspireAPI":
            agent = AnspireSearchAgent(config)
        else:
            raise ValueError(f"未知的搜索工具类型: {config.SEARCH_TOOL_TYPE}")
        st.session_state.agent = agent

        progress_bar.progress(10)

        # 生成报告结构
        status_text.text("正在生成报告结构...")
        log_research_stage(
            config.OUTPUT_DIR,
            "report_structure",
            "正在生成报告结构",
            attempt=attempt,
            retry_count=retry_count,
        )
        agent._generate_report_structure(query)
        progress_bar.progress(20)

        # 处理段落
        total_paragraphs = len(agent.state.paragraphs)
        for i in range(total_paragraphs):
            status_text.text(f"正在处理段落 {i + 1}/{total_paragraphs}: {agent.state.paragraphs[i].title}")
            log_research_stage(
                config.OUTPUT_DIR,
                f"paragraph_{i + 1}_initial_summary",
                f"正在处理段落 {i + 1}/{total_paragraphs}: {agent.state.paragraphs[i].title}",
                attempt=attempt,
                retry_count=retry_count,
                paragraph_index=i,
                paragraph_title=agent.state.paragraphs[i].title,
            )

            # 初始搜索和总结
            agent._initial_search_and_summary(i)
            progress_value = 20 + (i + 0.5) / total_paragraphs * 60
            progress_bar.progress(int(progress_value))

            # 反思循环
            log_research_stage(
                config.OUTPUT_DIR,
                f"paragraph_{i + 1}_reflection",
                f"段落 {i + 1}/{total_paragraphs} 初始总结完成，进入反思阶段",
                attempt=attempt,
                retry_count=retry_count,
                paragraph_index=i,
                paragraph_title=agent.state.paragraphs[i].title,
            )
            agent._reflection_loop(i)
            agent.state.paragraphs[i].research.mark_completed()

            progress_value = 20 + (i + 1) / total_paragraphs * 60
            progress_bar.progress(int(progress_value))

        # 生成最终报告
        status_text.text("正在生成最终报告...")
        logger.info("正在生成最终报告...")
        log_research_stage(
            config.OUTPUT_DIR,
            "final_report",
            "正在生成最终报告",
            attempt=attempt,
            retry_count=retry_count,
        )
        final_report = agent._generate_final_report()
        progress_bar.progress(90)

        # 保存报告
        status_text.text("正在保存报告...")
        logger.info("正在保存报告...")
        log_research_stage(
            config.OUTPUT_DIR,
            "saving_report",
            "正在保存报告",
            attempt=attempt,
            retry_count=retry_count,
        )
        agent._save_report(final_report)
        progress_bar.progress(100)

        latest_report = None
        latest_state = None
        try:
            output_dir = config.OUTPUT_DIR
            md_files = sorted(
                [
                    os.path.join(output_dir, name)
                    for name in os.listdir(output_dir)
                    if name.startswith("deep_search_report_") and name.endswith(".md")
                ],
                key=os.path.getmtime,
            )
            json_files = sorted(
                [
                    os.path.join(output_dir, name)
                    for name in os.listdir(output_dir)
                    if name.startswith("state_") and name.endswith(".json")
                ],
                key=os.path.getmtime,
            )
            latest_report = md_files[-1] if md_files else None
            latest_state = json_files[-1] if json_files else None
        except Exception as path_error:
            logger.warning(f"[MediaEngineRun] 读取输出文件路径失败: {path_error}")

        update_run_state(
            config.OUTPUT_DIR,
            status="completed",
            stage="completed",
            stage_message="研究完成并已落盘",
            completed_at=iso_now(),
            heartbeat_at=iso_now(),
            updated_at=iso_now(),
            report_path=latest_report,
            state_path=latest_state,
            error=None,
        )

        status_text.text("研究完成！")
        logger.info("研究完成！")
        # 显示结果
        display_results(agent, final_report)

    except Exception as e:
        import traceback
        error_traceback = traceback.format_exc()
        update_run_state(
            config.OUTPUT_DIR,
            status="error",
            stage="error",
            stage_message=f"研究过程中发生错误: {str(e)}",
            heartbeat_at=iso_now(),
            updated_at=iso_now(),
            error=error_traceback,
        )
        error_display = error_with_issue_link(
            f"研究过程中发生错误: {str(e)}",
            error_traceback,
            app_name="Media Engine Streamlit App"
        )
        st.error(error_display)
        logger.exception(f"研究过程中发生错误: {str(e)}")
    finally:
        heartbeat.stop()


def display_results(agent: DeepSearchAgent, final_report: str):
    """显示研究结果"""
    st.header("研究结果")

    # 结果标签页（已移除下载选项）
    tab1, tab2 = st.tabs(["研究小结", "引用信息"])

    with tab1:
        st.markdown(final_report)

    with tab2:
        # 段落详情
        st.subheader("段落详情")
        for i, paragraph in enumerate(agent.state.paragraphs):
            with st.expander(f"段落 {i + 1}: {paragraph.title}"):
                st.write("**预期内容:**", paragraph.content)
                st.write("**最终内容:**", paragraph.research.latest_summary[:300] + "..."
                if len(paragraph.research.latest_summary) > 300
                else paragraph.research.latest_summary)
                st.write("**搜索次数:**", paragraph.research.get_search_count())
                st.write("**反思次数:**", paragraph.research.reflection_iteration)

        # 搜索历史
        st.subheader("搜索历史")
        all_searches = []
        for paragraph in agent.state.paragraphs:
            all_searches.extend(paragraph.research.search_history)

        if all_searches:
            for i, search in enumerate(all_searches):
                query_label = search.query if search.query else "未记录查询"
                with st.expander(f"搜索 {i + 1}: {query_label}"):
                    paragraph_title = getattr(search, "paragraph_title", "") or "未标注段落"
                    search_tool = getattr(search, "search_tool", "") or "未标注工具"
                    has_result = getattr(search, "has_result", True)
                    st.write("**段落:**", paragraph_title)
                    st.write("**使用的工具:**", search_tool)
                    preview = search.content or ""
                    if not isinstance(preview, str):
                        preview = str(preview)
                    if len(preview) > 200:
                        preview = preview[:200] + "..."
                    st.write("**URL:**", search.url or "无")
                    st.write("**标题:**", search.title or "无")
                    st.write("**内容预览:**", preview if preview else "无可用内容")
                    if not has_result:
                        st.info("本次搜索未返回结果")
                    if search.score:
                        st.write("**相关度评分:**", search.score)


if __name__ == "__main__":
    main()
