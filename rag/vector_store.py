from dataclasses import dataclass, field
from pathlib import Path

import faiss
import jieba
from numpy.typing import NDArray
from rank_bm25 import BM25Okapi

from rag.hash_map import hash_map
from rag.models import Chunk


@dataclass
class VectorStore:
    index_path: Path = Path("./index")
    faiss_index: faiss.Index | None = None
    bm25_index: BM25Okapi | None = None
    _chunks: list[str] = field(default_factory=list)
    _metadata: list[dict] = field(default_factory=list)
    dim: int = 0

    def __post_init__(self):
        self.index_path = Path(self.index_path)
        self.index_path.mkdir(exist_ok=True, parents=True)

    def add(self, embedding: NDArray, chunk: Chunk) -> None:
        if not self.dim:
            self.dim = embedding.shape[-1]

        # 必须用 is None 判断：faiss.Index 有自己的 __len__，空索引会被 `not` 判成 False
        if self.faiss_index is None:
            self.faiss_index = faiss.IndexFlatIP(self.dim)
        self.faiss_index.add(embedding)
        self._chunks.append(chunk.content)
        chunk.metadata.update({"embedding": embedding})
        self._metadata.append(chunk.metadata)

    def save(self) -> None:
        import pickle

        if self.faiss_index is None or not self._chunks:
            # faiss.write_index(None, path) 不会报错，只会写入 4 个字节 "null"，
            # 之后 load 出来的索引不可用，所以这里必须直接失败。
            raise RuntimeError(
                "VectorStore 为空，拒绝保存：faiss_index 为 None 或没有任何 chunk。"
                "请确认文档目录能解析出文件，并且逐个 chunk 调用 add() 后再 save()。"
            )
        if self.faiss_index.ntotal != len(self._chunks):
            raise RuntimeError(
                f"索引与 chunk 数量不一致：faiss ntotal={self.faiss_index.ntotal}, "
                f"chunks={len(self._chunks)}"
            )

        faiss.write_index(self.faiss_index, str(self.index_path / "faiss.index"))
        with open(self.index_path / "chunk.pkl", "wb") as f:
            pickle.dump(self._chunks, f)
        # metadata 里有 ndarray(embedding) 和 Path(source)，JSON 序列化不了，用 pickle
        with open(self.index_path / "metadata.pkl", "wb") as f:
            pickle.dump(self._metadata, f)
        # Retriever 依赖 hash_map 把 chunk_id 映射回 chunk 和父文档，必须一起落盘
        with open(self.index_path / "hash_map.pkl", "wb") as f:
            pickle.dump(
                {
                    "docs": hash_map.id_to_doc_map,
                    "child_to_parent": hash_map.child_to_parent_map,
                },
                f,
            )

    def load(self) -> bool:
        import pickle

        needed = {
            name: self.index_path / name
            for name in ("faiss.index", "chunk.pkl", "metadata.pkl", "hash_map.pkl")
        }
        if not all(path.exists() for path in needed.values()):
            return False

        try:
            faiss_index = faiss.read_index(str(needed["faiss.index"]))
            with open(needed["chunk.pkl"], "rb") as f:
                chunks = pickle.load(f)
            with open(needed["metadata.pkl"], "rb") as f:
                metadata = pickle.load(f)
            with open(needed["hash_map.pkl"], "rb") as f:
                state = pickle.load(f)
        except Exception as error:  # 索引损坏（例如历史版本写出的 "null"）→ 当作没加载
            print(f"索引文件损坏，忽略并重建：{error}")
            return False

        if (
            faiss_index is None
            or not chunks
            or faiss_index.ntotal != len(chunks)
            or len(chunks) != len(metadata)
        ):
            print("索引与 chunk 数量不一致，忽略并重建")
            return False

        self.faiss_index = faiss_index
        self._chunks = chunks
        self._metadata = metadata
        self.dim = faiss_index.d
        hash_map.id_to_doc_map.update(state.get("docs", {}))
        hash_map.child_to_parent_map.update(state.get("child_to_parent", {}))
        hash_map.id_to_chunk_map.update(
            {
                meta["chunk_id"]: Chunk(content=content, metadata=meta)
                for content, meta in zip(chunks, metadata)
            }
        )
        return True

    def _build_bm25_index(self) -> None:
        if not self._chunks:
            print("请先初始化Chunks")
            return
        tokened_corpus = [list(jieba.cut(chunk_content)) for chunk_content in self._chunks]
        self.bm25_index = BM25Okapi(tokened_corpus)
