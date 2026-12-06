# 这是网页入口文件：负责界面、用户输入、会话保存，不负责检索算法本身。
"""带多轮历史问题改写的 Streamlit PDF 问答应用。"""
# hashlib：对 PDF 的二进制数据计算摘要（指纹），判断用户是否换了一份文件。
import hashlib
from itertools import chain
import logging
# os：判断和删除临时 PDF 文件。
import os
import re
# tempfile：把上传的字节数据暂存成真实 PDF 文件，供 PyMuPDF 用路径打开。
import tempfile
# Streamlit：用 Python 构建浏览器交互界面，简称 st。
import streamlit as st
# 在项目中将 RAG_engine.py 与本文件放在同一目录
# 从引擎导入三个函数：建库、准备检索证据、流式生成回答。
from RAG_engine import build_retriever, prepare_rag, stream_rag_answer


@st.cache_resource(ttl="1h", max_entries=4, show_spinner=False)
def get_cached_retriever(file_bytes):
    """同一 PDF 的检索器在页面刷新和会话间复用。"""
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as file:
            file.write(file_bytes)
            temp_path = file.name
        return build_retriever(temp_path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


_MARKDOWN_MARKERS = re.compile(r"\\[\\$`~()\[\]]?|\$+|`+|~+|\n[ \t]*\n")
_MATH_END = {"$$": "$$", "$": "$", r"\(": r"\)", r"\[": r"\]"}
_MATH_FENCE_LANGUAGES = {"math", "latex", "tex"}


def format_math(body, opening, closing):
    """把模型常用的 LaTeX 分隔符转为 Streamlit 支持的 Markdown。"""
    if opening == "$":
        return f"${body}$"
    if opening == r"\(":
        return "$" + body.strip() + "$"
    if opening == "$$" and body.startswith("\n") and "\n" in body[1:] and not body.rsplit("\n", 1)[-1].strip():
        return opening + body + closing
    body = body.strip()
    if len(opening) >= 3:  # math / latex / tex 围栏有时还带一层公式分隔符
        for start, end in _MATH_END.items():
            if body.startswith(start) and body.endswith(end) and len(body) > len(start) + len(end):
                body = body[len(start):-len(end)].strip()
                break
    return f"\n\n$$\n{body}\n$$\n\n"


def stream_complete_math(chunks):
    """让正文继续流式显示，公式闭合后再规范化并显示。"""
    pending = ""
    code_marker = ""
    for chunk in chain(chunks, (None,)):
        if chunk is not None:
            pending += chunk
        ready_end = len(pending)
        math_start = None
        math_body_start = 0
        math_opening = ""
        math_closing = ""
        formatted = []
        copied_end = 0

        for match in _MARKDOWN_MARKERS.finditer(pending):
            if match.start() < math_body_start:
                continue
            marker = match.group()
            # 块边界可能落在 $$、转义字符或代码标记中间。
            may_continue = marker.startswith(("$", "`", "~")) or marker == "\\"
            if chunk is not None and may_continue and match.end() == len(pending):
                ready_end = match.start()
                break

            if math_start is not None:
                if marker == math_closing:
                    formatted.append(pending[copied_end:math_start])
                    formatted.append(format_math(
                        pending[math_body_start:match.start()], math_opening, math_closing
                    ))
                    copied_end = match.end()
                    math_start = None
                elif math_opening in ("$", r"\(") and marker.startswith("\n"):
                    math_start = None
                continue

            if code_marker:
                if marker == code_marker:
                    code_marker = ""
            elif len(marker) >= 3 and marker[0] in "`~":
                line_end = pending.find("\n", match.end())
                if line_end == -1:
                    ready_end = match.start()
                    break
                language = pending[match.end():line_end].strip().lower()
                if language in _MATH_FENCE_LANGUAGES:
                    math_start = match.start()
                    math_body_start = line_end + 1
                    math_opening = math_closing = marker
                else:
                    code_marker = marker
            elif marker.startswith("`"):
                code_marker = marker
            elif marker in _MATH_END and (
                marker != "$" or (match.end() < len(pending) and not pending[match.end()].isspace())
            ):
                math_start = match.start()
                math_body_start = match.end()
                math_opening = marker
                math_closing = _MATH_END[marker]

        if math_start is not None:
            ready_end = math_start
        if ready_end:
            formatted.append(pending[copied_end:ready_end])
            pending = pending[ready_end:]
            yield "".join(formatted)

    # 服务端可能在公式中途结束，保留模型已经返回的原文。
    if pending:
        yield pending



######第一步. 设置浏览器标签页标题和图标；通常放在其他 Streamlit 页面指令前。
st.set_page_config(page_title="我的 RAG 知识库", page_icon="📚")
# 网页主标题。
st.title("📚 陈中禹 大模型 PDF 知识库问答")
# 灰色小字：向用户说明应用采用的技术与功能。
st.caption("BM25 + Chroma + Reranker + deepseek | 支持上下文追问")

# session_state：当前浏览器会话的小型内存字典，页面重新执行时仍能保留值。
if "retriever" not in st.session_state:
    # 当前还没有知识库检索器，None 是“尚未建立”的标记。
    st.session_state["retriever"] = None
# 用列表保存聊天记录，每项为 {"role": "user/assistant", "content": "..."}。
if "messages" not in st.session_state:
    # 首次进入页面时设置为空列表，防止引用不存在的键。
    st.session_state["messages"] = []
# file_id 保存当前 PDF 的指纹，用于切换文档时清空过期数据。
if "file_id" not in st.session_state:
    st.session_state["file_id"] = None



######第二步.上传pdf文档作为检索增强生成的补充文件
# with 表示在这个代码块内创建的组件显示在左侧边栏。
with st.sidebar:
    st.header("上传文档")
    # file_uploader 返回上传文件对象；尚未上传时为 None，type 限制选择 PDF。
    uploaded_file = st.file_uploader("请选择一个 PDF 文件", type="pdf")
    # 三元表达式：有文件才读取 bytes，否则返回 None；此时还不是磁盘文件。
    file_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
    # SHA-256 把文件内容变成稳定的十六进制摘要；同一文件内容通常同一摘要。
    current_file_id = hashlib.sha256(file_bytes).hexdigest() if file_bytes else None

    # 检测用户换 PDF；不能把 A 论文的知识库和聊天历史误用于 B 论文。
    if current_file_id != st.session_state["file_id"]:
        # 切换 PDF 时，不允许上一份 PDF 的聊天记录污染新文档
        st.session_state["file_id"] = current_file_id
        # 旧检索器作废，只有重新构建知识库才能继续答新文档。
        st.session_state["retriever"] = None
        # 旧对话清空，避免“上一份论文”的追问污染新文档。
        st.session_state["messages"] = []

    # 双重条件：用户确实上传 PDF 且点击按钮，才调用建库（Embedding 可能付费）。
    if uploaded_file is not None and st.button("开始构建知识库"):
        # 建库失败时保留页面；临时文件由缓存函数负责清理。
        try:
            # spinner：慢操作期间显示加载提示，但不影响 API 工作原理。
            with st.spinner("正在解析 PDF 并构建知识库..."):
                retriever = get_cached_retriever(file_bytes)
                # 将构建好的检索器保存起来，避免每次网页重跑都重新向量化。
                st.session_state["retriever"] = retriever
                st.session_state["messages"] = []
            # 页面显示成功提示；它只代表函数执行完毕，不代表未来问答一定准确。
            st.success("知识库构建成功！")
        # 若 PDF 解析/模型调用失败，这里捕获异常，避免整页报错退出。
        except Exception:
            logging.exception("知识库构建失败")
            st.error("知识库构建失败，请查看运行日志了解原因。")

    st.divider()
    # 只列出用户问题，方便浏览；当前版本不会写入 JSON，重启会话后不保证保留。
    st.subheader("历史问题（当前会话）")
    # 列表推导式筛出 user 消息，忽略 assistant 回答。
    question_list = [m["content"] for m in st.session_state["messages"] if m["role"] == "user"]
    if question_list:
        # enumerate(...,1) 给历史问题编号：1、2、3……
        for i, old_question in enumerate(question_list, 1):
            st.caption(f"{i}. {old_question}")
    else:
        st.caption("暂时没有提问记录")
    # 按钮用于开始新对话；只清历史，不删除当前 PDF 检索器。
    if st.button("清空当前聊天记录"):
        # 旧对话清空，避免“上一份论文”的追问污染新文档。
        st.session_state["messages"] = []
        # 通知 Streamlit 立即重新运行页面，使清空后的界面更新。
        st.rerun()

# 主区：没有知识库时显示提示，有知识库时展示聊天。
if st.session_state["retriever"] is None:
    st.info("请先上传 PDF 并构建知识库。")
else:
    st.subheader("💬 文档智能问答")
    # Streamlit 每次交互常重跑脚本，因此要把历史消息重新绘制出来。
    for msg in st.session_state["messages"]:
        # role 为 user/assistant，决定气泡头像与排版。
        with st.chat_message(msg["role"]):
            # 使用 Markdown 显示文字、列表和 $...$ 公式。
            content = msg["content"]
            if msg["role"] == "assistant":
                content = "".join(stream_complete_math((content,)))
            st.markdown(content)

    # 返回用户新输入的字符串；没提交时是 None。
    question = st.chat_input("例如：请把刚才 KH 积分的证明写得更详细")
    # 只有用户真正提交新问题，才进入下方“检索→回答”过程。
    if question:
        # 必须在本轮入库前复制历史：否则会把本次问题重复发给模型
        # 关键：先复制历史，避免刚输入的问题被同时当成“上一轮历史”。
        history = st.session_state["messages"].copy()
        # 将本轮用户问题入库，历史问题侧边栏和聊天区域才能完整显示。
        st.session_state["messages"].append({"role": "user", "content": question})
        # 立即显示用户问题气泡，提高交互反馈。
        with st.chat_message("user"):
            st.markdown(question)

        # 接下来的执行日志、流式答案、证据折叠框都显示在助手气泡内。
        with st.chat_message("assistant"):
            answer_slot = None
            try:
                # st.status：创建可展开的实际流程日志，并不是模型隐藏思考过程。
                with st.status("正在理解问题并检索论文...", expanded=True) as status:
                    # 定义回调函数；引擎调用 on_step(step) 时，网页就追加一条进度记录。
                    def update_progress(step):
                        st.write(step)
                    # 引擎先改写追问、检索和重排，再组装给模型的消息与证据片段。
                    messages, contexts = prepare_rag(
                        question,
                        st.session_state["retriever"],
                        on_step=update_progress,
                        # 给引擎提供“本轮之前”的历史，这是多轮追问成功的关键。
                        history=history,
                    )
                    # 结束检索阶段，收起日志；生成阶段随后开始。
                    status.update(label="问题改写、检索和精排已完成", state="complete", expanded=False)

                # 将已闭合的公式和正文交给 Streamlit，完整回答仍按原文拼接。
                answer_slot = st.empty()
                answer = answer_slot.write_stream(stream_complete_math(stream_rag_answer(messages)))
                # 点击才展开证据，便于用户检查答案是否来自原 PDF。
                with st.expander("查看检索到的文档片段"):
                    # 遍历最终保留的检索片段，标编号 1、2……
                    for i, context in enumerate(contexts, 1):
                        st.markdown(f"**片段 {i}**")
                        st.write(context)
                # 完整答案入库，下次提问会成为历史上下文的一部分。
                st.session_state["messages"].append({"role": "assistant", "content": answer})
            # 捕捉检索、改写、流式生成中的错误，并在页面显示。
            except Exception:
                logging.exception("回答生成失败")
                if answer_slot is not None:
                    answer_slot.empty()
                # 保持问答记录成对；失败的这轮不会污染下轮历史
                # 删除刚刚保存但未成功回答的本轮 user 问题，避免错误轮次影响后续上下文。
                st.session_state["messages"].pop()
                st.error("回答生成失败，请稍后重试或查看运行日志。")
