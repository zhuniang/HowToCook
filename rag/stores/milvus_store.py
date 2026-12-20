from __future__ import annotations

from pathlib import Path
from typing import Any

from numpy.typing import NDArray
from pymilvus import DataType, MilvusClient

from rag.models import Chunk

COLLECTION = "howtocook_chunks"
VECTOR_DIM = 768
BATCH_SIZE = 512
# embedder 使用 normalize_embeddings=True，归一化向量上 IP 等价于余弦相似度
METRIC_TYPE = "IP"


def _to_jsonable(meta: dict) -> dict[str, Any]:
    """把 chunk.metadata 转成可写入 JSON 字段的 dict（去掉向量、Path 等不可序列化对象）。"""
    result: dict[str, Any] = {}
    for key, value in meta.items():
        if key == "embedding":
            continue
        if isinstance(value, Path):
            result[key] = str(value)
        elif hasattr(value, "item"):  # numpy 标量
            result[key] = value.item()
        else:
            result[key] = value
    return result


class MilvusStore:
    def __init__(self, uri: str = "./milvus/milvus_howtocook.db", dim: int = VECTOR_DIM) -> None:
        Path(uri).parent.mkdir(parents=True, exist_ok=True)
        self.client = MilvusClient(uri)
        self.dim = dim

    def create_collection(self, client: MilvusClient | None = None, rebuild: bool = False) -> None:
        """创建集合并建索引；已存在时默认不重建，rebuild=True 才 drop 后重建。"""
        client = client or self.client
        if client.has_collection(COLLECTION):
            if not rebuild:
                return
            client.drop_collection(COLLECTION)

        index_params = client.prepare_index_params()
        index_params.add_index(field_name="embedding", index_type="AUTOINDEX", metric_type=METRIC_TYPE)
        index_params.add_index(field_name="doc_id", index_type="INVERTED")
        index_params.add_index(field_name="source", index_type="INVERTED")

        client.create_collection(
            collection_name=COLLECTION,
            schema=self._build_schema(client),
            index_params=index_params,
            consistency_level="Bounded",
        )

    def _build_schema(self, client: MilvusClient):
        schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(
            field_name="chunk_id",
            datatype=DataType.VARCHAR,
            is_primary=True,
            auto_id=False,
            max_length=36,          # UUID4 字符串长度 36
        )
        schema.add_field(
            field_name="content",
            datatype=DataType.VARCHAR,
            max_length=65535,       # UTF-8 字节数，中文约 2 万字
        )
        schema.add_field(
            field_name="embedding",
            datatype=DataType.FLOAT_VECTOR,
            dim=self.dim,
        )
        schema.add_field(
            field_name="source",
            datatype=DataType.VARCHAR,
            max_length=512,
        )
        schema.add_field(
            field_name="doc_id",
            datatype=DataType.VARCHAR,
            max_length=128,
        )
        schema.add_field(
            field_name="is_deleted",
            datatype=DataType.BOOL,
            default_value=False,
        )
        # 允许不传 metadata；插入时仍建议显式传 {}
        schema.add_field(
            field_name="metadata",
            datatype=DataType.JSON,
            nullable=True,
        )
        return schema

    def add_data(self, chunks: list[Chunk], chunk_embedding: NDArray, *, upsert: bool = False) -> None:
        from tqdm import tqdm

        vectors = chunk_embedding
        if hasattr(vectors, "reshape"):
            vectors = vectors.reshape(len(chunks), self.dim)

        rows: list[dict[str, Any]] = []
        for chunk, vector in zip(chunks, vectors):
            chunk_id = chunk.metadata["chunk_id"]
            doc_id = chunk.metadata.get("doc_id") or ""
            source = chunk.metadata.get("source") or ""

            vec = vector.tolist() if hasattr(vector, "tolist") else list(vector)
            rows.append(
                {
                    "chunk_id": chunk_id,
                    "content": chunk.content,
                    "embedding": vec,
                    "source": str(source or ""),
                    "doc_id": str(doc_id or ""),
                    "is_deleted": False,
                    "metadata": _to_jsonable(chunk.metadata),
                }
            )

        for start in tqdm(range(0, len(rows), BATCH_SIZE), desc="insert chunks"):
            batch = rows[start:start + BATCH_SIZE]
            if upsert:
                self.client.upsert(COLLECTION, batch)
            else:
                self.client.insert(COLLECTION, batch)

    def search(self, question_embedding: NDArray, top_k: int, filter_expr: str | None = None) -> list[dict]:
        query = question_embedding
        if getattr(query, "ndim", 1) == 2:
            query = query[0]
        query_vec = query.tolist() if hasattr(query, "tolist") else list(query)

        expr = "is_deleted == false"
        if filter_expr:
            expr = f"({expr}) and ({filter_expr})"

        res = self.client.search(
            collection_name=COLLECTION,
            data=[query_vec],
            anns_field="embedding",
            search_params={"metric_type": METRIC_TYPE},
            limit=top_k,
            filter=expr,
            output_fields=["chunk_id", "content", "doc_id", "source", "metadata"],
        )
        results = res[0] if res else []
        rows = []
        for hit in results:
            entity = hit.get("entity") or {}
            rows.append(
                {
                    "chunk_id": hit.get("chunk_id") or hit.get("id") or entity.get("chunk_id"),
                    "score": hit.get("distance"),
                    "content": entity.get("content"),
                    "doc_id": entity.get("doc_id"),
                    "source": entity.get("source"),
                    "metadata": entity.get("metadata"),
                }
            )
        return rows
