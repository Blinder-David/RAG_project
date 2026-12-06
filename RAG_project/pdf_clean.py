"""提取带 PDF 页码的数学论文文本。"""

import re
import unicodedata

import pymupdf as fitz
from langchain_core.documents import Document


_INTEGRAL_LIMITS = re.compile(r"∫[ \t]*\n[ \t]*([a-zA-Z0-9]+)[ \t]*\n[ \t]*([a-zA-Z0-9])(?=[ \t]*f[ \t]*\()")
_SUM_LIMITS = re.compile(r"∑\s*\n\s*([a-zA-Z0-9]+)\s*\n\s*([a-zA-Z]\s*=\s*[0-9]+)")


def clean_pdf_text(text):
    """仅整理明显的字符和上下限换行，不推测公式原意。"""
    text = unicodedata.normalize("NFKC", text).replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # PDF 常把积分、求和的上下限拆到不同行。
    text = _INTEGRAL_LIMITS.sub(r"∫_{\2}^{\1}", text)
    text = _SUM_LIMITS.sub(r"∑_{\2}^{\1}", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_pdf_with_pymupdf(file_path):
    """保留原文供检索；仅对几乎没有文字的图片页尝试 OCR。"""
    documents = []
    unreadable_pages = []
    with fitz.open(file_path) as pdf:
        for page_num, page in enumerate(pdf, 1):
            text = page.get_text("text")
            extraction = "text"
            if len(text.strip()) < 40 and page.get_images():
                try:
                    text = page.get_text(textpage=page.get_textpage_ocr(language="eng+chi_sim"))
                    extraction = "ocr"
                except Exception as exc:
                    print(f"PDF 第 {page_num} 页需要 OCR，但当前环境无法识别：{exc}")
                    unreadable_pages.append(page_num)
            if text.strip():
                documents.append(Document(page_content=text, metadata={"page": page_num, "extraction": extraction}))
        if len(unreadable_pages) > len(pdf) / 2:
            raise ValueError("超过半数页面需要 OCR，但当前环境无法识别；请安装 Tesseract 和语言数据。")
    if not documents:
        raise ValueError("PDF 未提取到可检索文本；请安装 OCR 支持或使用文字版 PDF。")
    return documents
