# 数学论文 PDF 问答系统

基于 PyMuPDF、BM25、Chroma、BGE 重排和 DeepSeek 的单文档 RAG 演示。页面入口是 `app_new.py`，检索流程在 `RAG_engine.py`，PDF 提取在 `pdf_clean.py`，评测入口是 `eval_new.py`。

仓库包含用于评测的原论文 PDF。网页也可以上传自己的文字版 PDF；随附的评测题只适用于原论文。

想先理解本次修改和参数试验，请看 `改动与评测说明.md`。

## 运行

建议 Python 3.12 或更新版本。创建虚拟环境并安装 `requirements.txt`，然后将 `.env.example` 复制成 `.env`，填入自己的 `DEEPSEEK_API_KEY` 和 `DASHSCOPE_API_KEY`。不要把 `.env` 提交到版本库。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/streamlit run app_new.py
```

首次问答会下载或加载 `BAAI/bge-reranker-base`。首次建库会调用百炼的 `text-embedding-v3` 并在 `.rag_cache/` 保存向量；同一 PDF 和同一切块配置再次建库时复用缓存。缓存包含文档文本，处理敏感 PDF 后请按需要删除该目录。扫描 PDF 的低文本量页面需要本机 Tesseract 及相应语言数据；无法 OCR 时程序会提示页码，但仍可处理其他文字页面。

## 评测

`eval_data.json` 是重新核对论文后编写的八道正式题，覆盖定义、定理条件、跨页证明、封面事实和无答案判断。`eval_holdout.json` 是七道扩展题，包括多轮追问。旧题文件已删除，当前评测只使用命令中通过 `--data` 指定的题集。先运行只看检索页码的模式，再运行完整 RAGAS，避免只根据一个总分调参数。

在 VS Code 中直接运行 `eval_new.py` 时，如果项目目录只有一份 PDF，脚本会自动使用它；有多份 PDF 时需通过 `--pdf` 指定。

```bash
.venv/bin/python eval_new.py --pdf 陈中禹毕业论文_终稿.pdf --data eval_data.json --mode retrieval --answers eval_retrieval.json
.venv/bin/python eval_new.py --pdf 陈中禹毕业论文_终稿.pdf --data eval_data.json --mode stream --output eval_result.csv --answers eval_answers.json
.venv/bin/python eval_new.py --pdf 陈中禹毕业论文_终稿.pdf --data eval_holdout.json --mode retrieval --output eval_holdout_retrieval.csv --answers eval_holdout_retrieval.json
```

评测会保存原始回答、证据和配置清单。报告中的人工页码召回率与 RAGAS 的 `context_recall` 是不同指标：前者检验是否找到标注的 PDF 页，后者由评审模型根据参考答案判断。无答案题需单独检查拒答是否合适，不纳入有答案题的四项平均。正式题集已更换，旧六题的 0.7295 等历史分数与新题集分数不可直接比较。两套新题仍来自同一篇论文，不能代表跨文档泛化能力。`retrieval` 模式通常不调用生成和 RAGAS，但多轮题的问题改写仍会调用 DeepSeek。

## 当前边界

- PyMuPDF 的字符提取和 OCR 都可能误读复杂公式；关键数学推导仍应对照原 PDF。
- 目前是单 PDF 会话问答，索引按文档哈希缓存在本机，不提供多用户权限隔离。
- 检索参数为 800 字符切块、120 重叠，BM25 6 条、向量 10 条，融合权重 0.3/0.7；证明类问题最终保留 4 条证据，其他问题保留 3 条。参数应结合新增题集继续比较。
