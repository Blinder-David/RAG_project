# os：读取操作系统环境变量，例如 DASHSCOPE_API_KEY。
import os
import unicodedata
import hashlib
from functools import lru_cache
from pathlib import Path
import jieba
# load_dotenv：把 .env 文件中的配置读到进程环境中（已有 export 的变量通常不会被覆盖）。
from dotenv import load_dotenv
# CrossEncoder：把“问题+候选文本”一起输入模型进行相关性打分，用于重排序。
from sentence_transformers import CrossEncoder

# LangChain 相关
# ChatOpenAI 负责文本生成；OpenAIEmbeddings 负责把文本转成数值向量。
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
# Chroma：向量数据库，存储 PDF 分块的 Embedding，并支持相似性搜索。
from langchain_chroma import Chroma
# 递归字符切分器：尽量沿段落、换行等边界拆分长文本。
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
# 提示词模板：将用户问题、检索证据、对话历史填入固定提示词。
from langchain_core.prompts import ChatPromptTemplate
# BM25：根据词项出现情况做关键词检索；默认处理中文时需要特别关注分词。
from langchain_community.retrievers import BM25Retriever
# EnsembleRetriever：融合 BM25 和 Chroma 的排序结果。
from langchain_classic.retrievers import EnsembleRetriever

# 导入你的自定义解析模块
# 项目自定义模块：读取 PDF，返回带正文和页码 metadata 的 Document 列表。
from pdf_clean import clean_pdf_text, parse_pdf_with_pymupdf

###### 第一步. 初始化全局配置和模型
# 加载环境配置；不是创建 API Key，也不会替你开通云服务。
load_dotenv()
# 从环境变量读取 DeepSeek 和 DashScope 的 API Key
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
dashscope_api_key = os.getenv("DASHSCOPE_API_KEY")
# base_url 指向百炼兼容 OpenAI API 的服务入口，必须与 Key 的权限和地域匹配。
deepseek_base_url = "https://api.deepseek.com"
dashscope_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"


#相当于准备好了一个可以调用大模型的工具，后续可以直接用 llm.invoke(messages) 来生成回答
# llm 是聊天模型客户端对象；在 invoke/stream 时才真正发送生成请求。
llm = ChatOpenAI(model="deepseek-flash", api_key=deepseek_api_key, base_url=deepseek_base_url)
#相当于准备好了一个可以生成向量的工具，后续可以直接用 embeddings.embed_documents(texts) 来生成向量
# embeddings 是“向量化服务对象”，并不是文档所有向量组成的集合。
embeddings = OpenAIEmbeddings(
# 这一项决定所调用的向量模型；如切换模型，原有文档索引也应重建。
    model="text-embedding-v3",
    api_key=dashscope_api_key,
    base_url=dashscope_base_url,
# 禁用 LangChain 内部的分词长度检查，改由服务端处理文本限制。
    check_embedding_ctx_length=False,
# 这里的 chunk_size=10 是 Embedding 一批处理的文本数量，不是文档切块长度。
    chunk_size=10
)


###### 第二步. 构建知识库和检索器；相同 PDF 的向量索引可复用
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
PAGE_BOUNDARY_MIN = 800
VECTOR_K = 10
BM25_K = 6
RETRIEVAL_WEIGHTS = (0.3, 0.7)
RERANK_MODEL = "BAAI/bge-reranker-base"
RERANK_FUSION_WEIGHTS = (0.6, 0.4)
RRF_K = 10
INDEX_VERSION = "pdf-math-v3"

def tokenize_for_bm25(text):
    """让中文词、英文缩写与 PDF 提取出的兼容字符能参与同一套匹配。"""
    text = unicodedata.normalize("NFKC", text).casefold()
    return [word for word in jieba.lcut_for_search(text) if any(char.isalnum() for char in word)]


def page_boundary_chunks(pages):
    """使用紧凑的跨页片段做检索，选中后提供更完整的续页证据。"""
    half = CHUNK_SIZE // 2
    for left, right in zip(pages, pages[1:]):
        first, last = left.metadata["page"], right.metadata["page"]
        if last != first + 1 or min(len(left.page_content), len(right.page_content)) < PAGE_BOUNDARY_MIN:
            continue
        tail = left.page_content[-half:]
        head = right.page_content[:half]
        tail = tail.split("\n", 1)[-1].strip() or tail.strip()
        head = head.rsplit("\n", 1)[0].strip() or head.strip()
        if tail and head:
            continuation = right.page_content[:CHUNK_SIZE]
            continuation = continuation.rsplit("\n", 1)[0].strip() or continuation.strip()
            yield Document(
                page_content=f"{tail}\n\n{head}",
                metadata={"page": first, "end_page": last, "evidence_text": clean_pdf_text(f"{tail}\n\n{continuation}")},
            )


# build_retriever：输入 PDF 路径，输出可调用 invoke(question) 的混合检索器。
# 这是“建库阶段”，不是每问一次都要重新建库。
def index_key(pdf_path):
    """PDF 或切块设置改变时自动生成新的缓存目录。"""
    digest = hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest()
    settings = f"{INDEX_VERSION}:{CHUNK_SIZE}:{CHUNK_OVERLAP}:{PAGE_BOUNDARY_MIN}:{embeddings.model}"
    return hashlib.sha256(f"{digest}:{settings}".encode()).hexdigest()[:24]


def build_retriever(pdf_path, cache_dir=None):
    print("正在使用 PyMuPDF 解析 PDF 并构建知识库...")
    #1.这一步中的docs是一个 Document 列表，每个 Document 对象包含 page_content 和 metadata（页码信息）
    # docs 是 Document 对象列表，每个对象有 page_content 和 metadata（如页码）。
    docs = parse_pdf_with_pymupdf(pdf_path)
    if any(doc.metadata.get("extraction") == "ocr" for doc in docs):
        print("部分页面使用了 OCR；请核对公式和页码对应关系。")

    #2.这一步中的 text_splitter 是一个文本切片器，用于将长文本切分成更小的片段，以便后续向量化和检索。
    # 单页内按 800 字符切分，保留约 120 字符重叠以补足切块边界的上下文。
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    #3.调用上面的text_splitter工具
    # 把 docs 从“按页”切为“按小段”，通常沿用原 Document 的页码信息。
    chunks = text_splitter.split_documents(docs)
    for chunk in chunks:
        chunk.metadata["evidence_text"] = clean_pdf_text(chunk.page_content)
    chunks.extend(page_boundary_chunks(docs))
    if not chunks:
        raise ValueError("PDF 没有可建立索引的文本片段。")

    #4.这一步是把切片后的数据做向量化，存入Chroma 向量数据库。
    #chunks是切片后的文档列表，embeddings 是向量化工具
    #Chroma.from_documents 会返回一个向量数据库对象 vectorstore。
    # 缓存未命中时发送 Embedding 请求；相同文档和配置复用本地索引。
    cache_root = Path(cache_dir) if cache_dir else Path(__file__).resolve().parent / ".rag_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    key = index_key(pdf_path)
    vectorstore = Chroma(collection_name="rag_chunks", persist_directory=str(cache_root / key), embedding_function=embeddings)
    if vectorstore._collection.count() != len(chunks):
        print(f"向量缓存未命中：正在为 {len(chunks)} 个片段生成向量...")
        vectorstore.add_documents(chunks, ids=[f"{key}-{i}" for i in range(len(chunks))])
    else:
        print(f"向量缓存命中：复用 {len(chunks)} 个片段。")

    # 向量检索器
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": VECTOR_K})
    # BM25 检索器
    bm25_retriever = BM25Retriever.from_documents(chunks, preprocess_func=tokenize_for_bm25)
    bm25_retriever.k = BM25_K

    # 混合检索器 (权重 3:7)
    # 融合两个检索器的排名；权重不是“结果比例”，最终还会去重。
    retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        # 与上面列表顺序一致：BM25 贡献 0.3，向量检索贡献 0.7。
        weights=list(RETRIEVAL_WEIGHTS)
    )
    # 把检索器返回给网页，网页存入 session_state，供后续多轮提问复用。
    return retriever



###### 第三步. 检索之后加入Rerank精排
# 👇 加上这一行，把模型加载到内存里，并赋值给 cross_encoder 变量
@lru_cache(maxsize=1)
def get_cross_encoder():
    """首次需要精排时才加载模型，之后复用。"""
    print("正在加载本地 Rerank 模型...")
    return CrossEncoder(RERANK_MODEL)
# documents 已按混合检索排名排列，top_n 控制最终保留的证据数量。
def rerank_documents(query, documents, top_n=3):
    # 若初步检索没有结果，直接返回空列表，避免对空输入进行模型打分。
    if not documents:
        return []
    # 计算 query 和每个 document 的相关性分数
    # 构造二维列表：[[问题, 片段1], [问题, 片段2], ...]。
    pairs = [[query, doc.page_content] for doc in documents]
    # scores 与 documents 一一对应，是相关性打分；不是概率，也不一定在 0~1。
    scores = get_cross_encoder().predict(pairs)
    # 倒数排名融合保留初检的信号，避免 BGE 独立重排把跨页证据压到候选后部。
    initial_ranks = range(1, len(documents) + 1)
    bge_order = sorted(initial_ranks, key=lambda rank: scores[rank - 1], reverse=True)
    bge_ranks = {initial: rank for rank, initial in enumerate(bge_order, 1)}
    fused = sorted(
        initial_ranks,
        key=lambda initial: RERANK_FUSION_WEIGHTS[0] / (RRF_K + bge_ranks[initial])
        + RERANK_FUSION_WEIGHTS[1] / (RRF_K + initial),
        reverse=True,
    )

    # 优先覆盖不同页段；证据不足时再用同页的其他片段补足。
    selected, repeated_pages = [], []
    seen = set()
    for rank in fused:
        doc = documents[rank - 1]
        page_range = (doc.metadata.get("page"), doc.metadata.get("end_page"))
        if page_range in seen:
            repeated_pages.append(doc)
        else:
            selected.append(doc)
            seen.add(page_range)
    return (selected + repeated_pages)[:top_n]



###### 第四步. 实现多轮对话：问题改写 + 检索 + 构造 Prompt
# history 中每条记录形如 {"role": "user"/"assistant", "content": "..."}

# HISTORY_TURNS 只控制送进改写/生成 Prompt 的历史长度，非持久化存储时长。
HISTORY_TURNS = 3  # 最近 3 轮用户和助手的消息，避免上下文无限变长
# FINAL_TOP_N 控制 CrossEncoder 之后最终进入生成 Prompt 的证据数。
FINAL_TOP_N = 3
PROOF_TOP_N = 4
NO_EVIDENCE_ANSWER = "未检索到可用的文档片段，无法依据这份 PDF 回答。"


# 历史整理函数：只保留可用消息，不修改传入列表。
def recent_history(history, max_turns=HISTORY_TURNS):
    """只读取已经完成的历史对话；不包含本轮问题。"""
    # 没有上一轮聊天时，原问题本身即可检索，省去一次付费模型调用。
    if not history:
        return []
    # 列表推导：过滤 role 不合法、content 不是非空字符串的消息。
    valid = [m for m in history if m.get("role") in ("user", "assistant")
             and isinstance(m.get("content"), str) and m["content"].strip()]
    # 负索引从末尾向前取；最多拿 2*轮数 条消息，不保证恰好成对。
    return valid[-2 * max_turns:]


# 核心新功能：把“请再详细一些”改写成独立完整的检索问题。
# 对话记忆在这里帮助检索“找对材料”，而非直接充当事实证据。
def rewrite_question(question, history=None):
    """把依赖上下文的追问改成能独立检索的提问；无历史时不额外调用 API。"""
    # 先清洗、截断历史，避免所有旧聊天无限塞进 Prompt。
    history = recent_history(history)
    # 没有上一轮聊天时，原问题本身即可检索，省去一次付费模型调用。
    if not history:
        return question

    # 这是“生成答案”阶段用的历史，而上面的 history_text 是“问题改写”用的。
    history_text = "\n".join(
        f"{'用户' if item['role'] == 'user' else '助手'}：{item['content'][:1200]}"
        for item in history
    )
    # 改写专用提示词：只输出可检索问题，不要求回答数学问题。
    rewrite_prompt = (
        "你是文档问答系统的检索问题改写助手。\n"
        "请结合历史对话，将最新问题改写成一个完整、独立、适合检索 PDF 的问题。\n"
        "若最新问题已经清楚独立，原样返回。不要回答问题，不要编造背景，"
        "不要添加文档中没有证据的事实。只输出一行改写后的问题。\n\n"
        f"历史对话：\n{history_text}\n\n最新问题：{question}"
    )
    try:
        # 每次有历史时可能额外调用一次 deepseek；因此多轮追问会增加 Token 和延迟。
        rewritten = llm.invoke(rewrite_prompt).content
        # 确保 API 返回非空字符串，避免把空文本交给检索器。
        if isinstance(rewritten, str) and rewritten.strip():
            # 去掉首尾空格和引号；得到最终 search_question。
            return rewritten.strip().strip('"“”')
    # API 失败时不让整个问答崩溃：打印原因，然后回退原始问题。
    except Exception as exc:
        print(f"问题改写失败，回退到原问题：{exc}")
    return question


# prepare_rag：输入本轮问题、检索器、可选进度回调和历史；返回 Prompt 消息与证据文本。
# 网页传 history，旧评测不传 history → 仍可进行单轮评测。
def prepare_rag(question, retriever, on_step=None, history=None):
    """网页可传 history，旧版 eval.py 不传 history 时行为保持单轮。"""
    # 内部小函数：统一处理“终端 print + 网页 st.status 日志”。
    def report(message):
        print(message)
        # 回调函数是“把函数当参数传入”：这里不需要 import Streamlit。
        if on_step is not None:
            on_step(message)

    # 先清洗、截断历史，避免所有旧聊天无限塞进 Prompt。
    history = recent_history(history)
    if history:
        report("正在结合历史对话改写检索问题...")
    # 原问与 search_question 可以不同：用户原话用于回答，改写问题用于找资料。
    search_question = rewrite_question(question, history)
    if search_question != question:
        report(f"检索问题：{search_question}")

    report("正在进行 BM25 + Chroma 混合检索...")
    # 检索器混合 BM25 和 Chroma；关键是用完整的改写问题，而非“再详细一些”。
    docs = retriever.invoke(search_question)  # 注意使用改写后问题
    report(f"初步检索完成：找到 {len(docs)} 个片段")

    if docs:
        report("正在使用 CrossEncoder 重新排序...")
        # CrossEncoder 用改写问题重排，再选前 FINAL_TOP_N 个。
        needs_proof = any(term in question for term in ("证明", "推导", "证法", "步骤"))
        docs = rerank_documents(search_question, docs, top_n=PROOF_TOP_N if needs_proof else FINAL_TOP_N)
    report(f"精排完成：保留 {len(docs)} 个片段")
    if not docs:
        report("没有检索到可用证据，直接返回无法回答。")
        return [], []

    # 生成、评测和网页证据使用相同的片段，页码以 PDF 文件页为准。
    contexts = []
    for doc in docs:
        page = doc.metadata.get("page")
        end_page = doc.metadata.get("end_page")
        page_range = f"{page} 至 {end_page}" if end_page is not None else page
        label = f"【PDF 第 {page_range} 页】\n" if page is not None else ""
        contexts.append(label + doc.metadata.get("evidence_text", doc.page_content))
    # 两个换行隔开片段，降低相邻证据混淆；没有文档时提供显式提示。
    context_text = "\n\n".join(contexts) if contexts else "（未检索到相关文档片段）"
    report("正在构建 Prompt...")

    # 这是“生成答案”阶段用的历史，而上面的 history_text 是“问题改写”用的。
    history_text = "\n".join(
        f"{'用户' if m['role'] == 'user' else '助手'}：{m['content'][:1200]}"
        for m in history
    ) or "（无）"

    # 核心 Prompt：明确历史只能用于理解指代，回答仍以本轮检索到的 PDF 证据为依据。
    rules = """你是一个严谨的数学 PDF 文档问答助手。
1. 根据检索原文直接回答本轮问题。先给答案，再补充必要依据；仅用历史理解指代。
2. 只有用户要求证明时才展开推导。若原文同时给出多个版本，标清各自的前提与结论。证据支持到哪一步就写到哪一步，并指出缺失的关键步骤。
3. 具体定理编号、例子和页码必须有原文依据。提取出的公式有歧义时，说明歧义，避免猜测符号。
4. 行内公式使用同一行的 $...$，公式与 $ 之间不留空格。独立公式前后留空行，开头和结尾的 $$ 分别独占一行。公式直接写在 Markdown 中。
5. 若证据完全不足，只用一句话说明缺少的具体信息及因此无法判断的内容。省去与问题无关的文档背景。"""
    template = """【最近对话（仅供消歧）】
{history}

【当前检索问题】
{search_question}

【检索到的原文】
{context}

【用户本轮的问题】
{question}
"""
    # 只创建模板对象，还没有发送任何模型请求。
    prompt = ChatPromptTemplate.from_messages([("system", rules), ("human", template)])
    # 将 {history}/{context}/{question} 等占位符替换成实际内容。
    messages = prompt.format_messages(
        history=history_text,
        search_question=search_question,
        context=context_text,
        question=question,
    )
    report("Prompt 构建完成，准备调用 deepseek")
    # messages 送给 llm；contexts 返回网页作为“查看检索片段”的可展开证据。
    return messages, contexts



###### 第五步. 保留原来的普通问答接口
# 非流式接口：用于 eval.py 或脚本批量评测；不传历史就是单轮 RAG。
def run_rag(question, retriever):

    messages, contexts = prepare_rag(
        question,
        retriever
    )

    # 等 deepseek 把全部结果生成完，才得到 response；比 stream 更适合批量评测。
    if not contexts:
        return NO_EVIDENCE_ANSWER, []
    response = llm.invoke(messages)

    # 返回二元组 (完整回答字符串, 证据片段列表)。
    return response.content, contexts



###### 第六步. 新增流式回答接口
# 流式接口：给 Streamlit 的 st.write_stream 使用。
def stream_rag_answer(messages):

    if not messages:
        yield NO_EVIDENCE_ANSWER
        return

    # 一个 chunk 是模型逐段返回的消息增量；不保证严格“一字一个”。
    for chunk in llm.stream(messages):
        # 过滤空片段和非字符串内容，避免页面输出异常。
        if isinstance(chunk.content, str) and chunk.content:
            #这里的 yield 是一个生成器函数，它会逐步返回大模型生成的内容，而不是一次性返回完整的回答
            # yield 先交出当前文本块，让网页显示，再继续等待下一块。
            yield chunk.content
