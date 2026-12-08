"""DocumentParser 的单元测试。

运行方式：

    uv run pytest tests/test_document.py -v

测试只操作 pytest 的 tmp_path，不依赖 dishes/ 下的真实食谱，
因此可以在任何机器上重复运行。
"""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest

from rag.document_parser import DocumentParser
from rag.models import Document


@pytest.fixture()
def parser() -> DocumentParser:
    """每个用例一个干净的解析器实例。"""
    return DocumentParser()


@pytest.fixture()
def tree(tmp_path: Path) -> Path:
    """构造一棵小目录树：两个受支持文件（含子目录）+ 一个无关文件。"""
    root = tmp_path / "dishes"
    (root / "aquatic").mkdir(parents=True)
    (root / "aquatic" / "清蒸鲈鱼.md").write_text(
        "# 清蒸鲈鱼\n\n## 材料\n\n鲈鱼一条\n", encoding="utf-8"
    )
    (root / "readme.txt").write_text("纯文本内容\n", encoding="utf-8")
    (root / "cover.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    return root


def test_parser_collects_supported_files_recursively(parser, tree):
    """md / txt 都会被收录，且会递归进入子目录。"""
    docs = parser.parser(str(tree))

    assert len(docs) == 2
    assert all(isinstance(doc, Document) for doc in docs)


def test_parser_reads_file_content_as_utf8(parser, tree):
    """每个文件的正文要读对，中文不能乱码。"""
    docs = parser.parser(str(tree))
    by_name = {Path(doc.metadata["source"]).name: doc for doc in docs}

    assert by_name["清蒸鲈鱼.md"].content == "# 清蒸鲈鱼\n\n## 材料\n\n鲈鱼一条\n"
    assert by_name["readme.txt"].content == "纯文本内容\n"


def test_metadata_source_is_the_file_not_the_root(parser, tree):
    """metadata["source"] 必须指向具体文件，而不是传入的根目录。"""
    docs = parser.parser(str(tree))

    sources = {Path(doc.metadata["source"]) for doc in docs}
    assert sources == {
        tree / "aquatic" / "清蒸鲈鱼.md",
        tree / "readme.txt",
    }
    assert all(source.is_file() for source in sources)


def test_parser_ignores_unsupported_suffixes(parser, tree):
    """png 这类不在白名单里的文件不应产生 Document。"""
    docs = parser.parser(str(tree))

    assert not any(Path(doc.metadata["source"]).suffix == ".png" for doc in docs)


def test_doc_ids_are_unique(parser, tree):
    """每个 Document 的 doc_id 都不重复。"""
    docs = parser.parser(str(tree))

    assert len({doc.doc_id for doc in docs}) == len(docs)


def test_parser_returns_empty_list_for_empty_directory(parser, tmp_path):
    """空目录返回空列表，不抛异常。"""
    empty = tmp_path / "empty"
    empty.mkdir()

    assert parser.parser(str(empty)) == []


def test_parser_returns_empty_list_for_missing_path(parser, tmp_path):
    """路径不存在时静默返回空列表，而不是抛 FileNotFoundError。"""
    assert parser.parser(str(tmp_path / "does-not-exist")) == []


def test_parser_keeps_empty_file_as_empty_document(parser, tmp_path):
    """空文件不崩溃，返回 content 为空的 Document（脏数据清理留给后续步骤）。"""
    (tmp_path / "empty.md").write_text("", encoding="utf-8")

    docs = parser.parser(str(tmp_path))

    assert len(docs) == 1
    assert docs[0].content == ""


def test_dispatch_hands_each_matched_file_to_its_parser(parser, tmp_path, monkeypatch):
    """分发逻辑必须把命中的文件对象传给解析函数，而不是根目录。"""
    seen: list[Path] = []

    def fake_parse(file_path: Path) -> Document:
        seen.append(Path(file_path))
        return Document(
            content="stub",
            metadata={"source": file_path},
            doc_id=uuid.uuid4(),
        )

    monkeypatch.setitem(parser.parse_dict, ".md", fake_parse)
    target = tmp_path / "a.md"
    target.write_text("hi", encoding="utf-8")

    parser.parser(str(tmp_path))

    assert seen == [target]


def test_pdf_suffix_is_dispatched_to_pdf_parser(parser, tmp_path, monkeypatch):
    """pdf 走 pdf_parser；这里用桩替换，避免真的加载 PDF 依赖。"""
    seen: list[Path] = []

    def fake_pdf(file_path: Path) -> Document:
        seen.append(Path(file_path))
        return Document(
            content="pdf",
            metadata={"source": file_path},
            doc_id=uuid.uuid4(),
        )

    monkeypatch.setitem(parser.parse_dict, ".pdf", fake_pdf)
    target = tmp_path / "menu.pdf"
    target.write_bytes(b"%PDF-1.4 fake")

    parser.parser(str(tmp_path))

    assert seen == [target]
