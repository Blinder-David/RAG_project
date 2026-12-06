import argparse
import hashlib
import json
import platform
import re
import time
from pathlib import Path
from importlib.metadata import version

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig

# 从 RAG_engine 中复用完全相同的模型、参数、检索、Prompt 与回答逻辑。
# CrossEncoder 在第一次实际精排时才加载。
from RAG_engine import (
    build_retriever,
    prepare_rag,
    stream_rag_answer,
    run_rag,
    llm,
    embeddings,
    CHUNK_SIZE, CHUNK_OVERLAP, PAGE_BOUNDARY_MIN, VECTOR_K, BM25_K, RETRIEVAL_WEIGHTS,
    FINAL_TOP_N, PROOF_TOP_N, INDEX_VERSION, RERANK_MODEL, RERANK_FUSION_WEIGHTS, RRF_K,
)


PAGE_PATTERN = re.compile(r"PDF 第 (\d+)(?: 至 (\d+))? 页")


def retrieved_pages(contexts):
    pages = set()
    for context in contexts:
        match = PAGE_PATTERN.search(context)
        if match:
            first, last = int(match.group(1)), int(match.group(2) or match.group(1))
            pages.update(range(first, last + 1))
    return pages


def page_recall(contexts, reference_pages):
    if not reference_pages:
        return None
    return len(retrieved_pages(contexts) & set(reference_pages)) / len(set(reference_pages))


def parse_args():
    parser = argparse.ArgumentParser(description="对当前 PDF-RAG 项目进行 RAGAS 评测")
    parser.add_argument("--pdf", help="要评测的 PDF；省略时自动使用项目目录中唯一的一份 PDF")
    parser.add_argument("--data", default="eval_data.json", help="题目与参考答案 JSON 路径")
    parser.add_argument("--limit", type=int, default=0, help="先评测前 N 题；0 表示全部")
    parser.add_argument("--mode", choices=["stream", "invoke", "retrieval"], default="stream",
                        help="retrieval 只评估证据页；多轮题的改写仍需调用回答模型")
    parser.add_argument("--output", default="eval_result.csv", help="RAGAS 评分 CSV 输出路径")
    parser.add_argument("--answers", default="eval_answers.json", help="原始问答和证据 JSON 输出路径")
    return parser.parse_args()


def load_cases(path):
    with path.open("r", encoding="utf-8") as f:
        cases = json.load(f)
    if not isinstance(cases, list) or not cases:
        raise ValueError("评测数据必须是非空 JSON 数组")
    seen_ids, seen_questions = set(), set()
    for i, item in enumerate(cases, 1):
        if not isinstance(item, dict) or not isinstance(item.get("question"), str) or not isinstance(item.get("ground_truth"), str):
            raise ValueError(f"第 {i} 道题需要包含字符串 question 和 ground_truth")
        if not item["question"].strip() or not item["ground_truth"].strip():
            raise ValueError(f"第 {i} 道题的问题和参考答案不能为空")
        case_id = item.get("case_id", str(i))
        if not isinstance(case_id, str) or not case_id.strip() or case_id in seen_ids:
            raise ValueError(f"第 {i} 道题的 case_id 必须是非重复字符串")
        if item["question"] in seen_questions:
            raise ValueError(f"第 {i} 道题与前面的题目重复")
        seen_ids.add(case_id)
        seen_questions.add(item["question"])
        pages = item.get("reference_pages", [])
        if not isinstance(pages, list) or any(not isinstance(page, int) or page < 1 for page in pages):
            raise ValueError(f"第 {i} 道题的 reference_pages 必须为正整数列表")
        if not isinstance(item.get("answerable", True), bool):
            raise ValueError(f"第 {i} 道题的 answerable 必须为布尔值")
        if item.get("answerable", True) and not pages:
            raise ValueError(f"第 {i} 道有答案题需要 reference_pages")
        if not item.get("answerable", True) and pages:
            raise ValueError(f"第 {i} 道无答案题不应指定 reference_pages")
        if not isinstance(item.get("history", []), list):
            raise ValueError(f"第 {i} 道题的 history 必须为消息列表")
    return cases


def answer_question(question, retriever, mode, history=None):
    """返回 (完整答案, 最终精排上下文)，与网页版使用同一检索流程。"""
    if mode == "invoke" and not history:
        return run_rag(question, retriever)

    # 网页版的实际执行顺序：先 prepare_rag，再逐块 stream_rag_answer。
    messages, contexts = prepare_rag(question, retriever, history=history)
    if mode == "retrieval":
        return "", contexts
    answer = llm.invoke(messages).content if mode == "invoke" and messages else "".join(stream_rag_answer(messages))
    return answer, contexts


def score_records(records, output_path):
    """对同一份回答与证据运行完整 RAGAS 评审。"""
    dataset = Dataset.from_dict({
        "question": [r["question"] for r in records],
        "answer": [r["answer"] for r in records],
        "contexts": [r["contexts"] for r in records],
        "ground_truth": [r["ground_truth"] for r in records],
    })
    # DeepSeek 只接受 n=1。bypass_n 让 RAGAS 用独立请求生成所需样本。
    # 评审使用单独的配置，避免改变应用生成答案时的推理设置。
    judge = llm.model_copy(update={"extra_body": {"thinking": {"type": "disabled"}}, "temperature": 0})
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=LangchainLLMWrapper(judge, bypass_n=True, bypass_temperature=True),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
        run_config=RunConfig(max_workers=8, timeout=120),
        raise_exceptions=False,
    )
    df = result.to_pandas()
    df["latency_seconds"] = [r["latency_seconds"] for r in records]
    df["page_recall"] = [r["page_recall"] for r in records]
    df["answerable"] = [r["answerable"] for r in records]
    df["case_id"] = [r["case_id"] for r in records]
    df["category"] = [r["category"] for r in records]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\n评测完成。详细评分已保存：{output_path}")

    scores = df.loc[df["answerable"], [metric.name for metric in metrics]]
    print("以下汇总仅含有答案题；无答案题请单独人工检查拒答是否正确。")
    print("各指标平均分与有效样本数：")
    print(scores.agg(["mean", "count"]).transpose().to_string())
    if scores.isna().any().any():
        print("部分指标缺失，无法计算可比的四项等权平均。")
    else:
        print(f"四项等权平均：{scores.mean().mean():.4f}")
    return df


def main():
    args = parse_args()
    if args.limit < 0:
        raise ValueError("--limit 不能小于 0")

    if args.pdf:
        pdf_path = Path(args.pdf).expanduser().resolve()
    else:
        pdf_files = sorted(Path(__file__).resolve().parent.glob("*.pdf"))
        if len(pdf_files) != 1:
            raise ValueError(f"项目目录找到 {len(pdf_files)} 份 PDF，请用 --pdf 明确指定要评测的文件。")
        pdf_path = pdf_files[0]
        print(f"自动选择 PDF：{pdf_path.name}")
    data_path = Path(args.data).expanduser().resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"找不到 PDF：{pdf_path}")
    if not data_path.is_file():
        raise FileNotFoundError(f"找不到题库：{data_path}")

    cases = load_cases(data_path)
    if args.limit:
        cases = cases[:args.limit]
    print(f"评测题目：{len(cases)} 道；回答方式：{args.mode}")
    manifest = {
        "pdf_sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ("ragas", "streamlit", "langchain-chroma", "sentence-transformers", "pymupdf")},
        "settings": {
            "index_version": INDEX_VERSION, "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP,
            "page_boundary_min": PAGE_BOUNDARY_MIN,
            "vector_k": VECTOR_K, "bm25_k": BM25_K, "retrieval_weights": RETRIEVAL_WEIGHTS,
            "final_top_n": FINAL_TOP_N, "proof_top_n": PROOF_TOP_N,
            "rerank_model": RERANK_MODEL, "rerank_fusion_weights": RERANK_FUSION_WEIGHTS,
            "rrf_k": RRF_K,
            "embedding_model": embeddings.model, "answer_model": llm.model_name,
            "judge_model": llm.model_name, "judge_temperature": 0,
            "mode": args.mode, "case_count": len(cases),
        },
        "dataset": data_path.name,
    }
    manifest_path = Path(args.output).with_suffix(".manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("正在建立与 app_new 相同的知识库（会消耗 Embedding Token）...")
    retriever = build_retriever(str(pdf_path))

    records = []
    for i, item in enumerate(cases, 1):
        question = item["question"]
        print(f"\n[{i}/{len(cases)}] {question}")
        start = time.perf_counter()
        answer, contexts = answer_question(question, retriever, args.mode, item.get("history"))
        elapsed = round(time.perf_counter() - start, 2)
        if not isinstance(answer, str):
            raise TypeError(f"第 {i} 道回答不是字符串：{type(answer).__name__}")
        if not isinstance(contexts, list) or not all(isinstance(c, str) for c in contexts):
            raise TypeError(f"第 {i} 道上下文必须为字符串列表")
        records.append({
            "case_id": item.get("case_id", str(i)),
            "category": item.get("category", "未分类"),
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "ground_truth": item["ground_truth"],
            "reference_pages": item.get("reference_pages", []),
            "page_recall": page_recall(contexts, item.get("reference_pages", [])),
            "answerable": item.get("answerable", True),
            "history": item.get("history", []),
            "latency_seconds": elapsed,
        })
        print(f"回答完成，证据片段 {len(contexts)} 个，耗时 {elapsed}s")

    # 先保存原始回答，防止 RAGAS 计费、权限或版本异常导致结果丢失。
    answers_path = Path(args.answers)
    answers_path.parent.mkdir(parents=True, exist_ok=True)
    answers_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"原始结果已保存：{answers_path}")

    page_scores = [r["page_recall"] for r in records if r["page_recall"] is not None]
    if page_scores:
        print(f"人工标注页码的召回率：{sum(page_scores) / len(page_scores):.4f}（{len(page_scores)} 题）")
    if args.mode == "retrieval":
        return

    print("\n开始 RAGAS 评分（评审模型会额外消耗 Token）...")
    score_records(records, Path(args.output))


if __name__ == "__main__":
    main()
