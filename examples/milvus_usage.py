"""Milvus Lite 在 HowToCook 中的使用示例。

运行：
    .venv\\Scripts\\python.exe examples\\milvus_usage.py

数据写在 milvus/demo.db/（每次运行重建，可随时删除该目录）。

演示内容：
  1. 建表：chunk 文本 + dense 向量 + sparse 向量（BM25 Function 自动生成）
  2. 用项目里的 Embedder（BAAI/bge-base-zh-v1.5）生成 dense 向量并插入
  3. hybrid_search：dense + sparse 两路召回，RRFRanker 融合
  4. 标量过滤：只搜某个 category
  5. query：按 doc_id 取回某道菜的全部 chunk
  6. delete：按 doc_id 删除（菜品删除/更新场景）
  7. upsert：按 chunk_id 覆盖更新
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pymilvus import (
    AnnSearchRequest,
    DataType,
    Function,
    FunctionType,
    MilvusClient,
    RRFRanker,
)

from rag.embedder import Embedder

COLLECTION = "howtocook_chunks"


def create_collection(client: MilvusClient, dim: int) -> None:
    if client.has_collection(COLLECTION):
        client.drop_collection(COLLECTION)

    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
    schema.add_field("source", DataType.VARCHAR, max_length=512)
    schema.add_field("category", DataType.VARCHAR, max_length=64)
    schema.add_field(
        "text",
        DataType.VARCHAR,
        max_length=8192,
        enable_analyzer=True,
        # 默认是 search 模式（cut_for_search），exact 更接近项目里 jieba.cut 的分词
        analyzer_params={"tokenizer": {"type": "jieba", "mode": "exact"}},
    )
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=dim)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    # 插入时 Milvus 自动用 text 生成 sparse（BM25），不需要手工传 sparse
    schema.add_function(
        Function(
            name="bm25_fn",
            function_type=FunctionType.BM25,
            input_field_names=["text"],
            output_field_names=["sparse"],
        )
    )

    index_params = client.prepare_index_params()
    index_params.add_index(field_name="dense", index_type="AUTOINDEX", metric_type="COSINE")
    index_params.add_index(
        field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25"
    )
    client.create_collection(COLLECTION, schema=schema, index_params=index_params)


def hybrid_search(
    client: MilvusClient,
    embedder: Embedder,
    question: str,
    *,
    category: str | None = None,
    top_k: int = 3,
) -> list[dict]:
    qvec = embedder.embed([question])[0].tolist()
    # 注意：pymilvus 3.0.4 的 hybrid_search 没有顶层 filter 参数，
    # 标量过滤要放到每个 AnnSearchRequest 的 expr 里（否则参数会被忽略）。
    expr = f'category == "{category}"' if category else None
    reqs = [
        AnnSearchRequest(
            data=[qvec],
            anns_field="dense",
            param={"metric_type": "COSINE"},
            limit=top_k * 2,
            expr=expr,
        ),
        AnnSearchRequest(
            data=[question],
            anns_field="sparse",
            param={"metric_type": "BM25"},
            limit=top_k * 2,
            expr=expr,
        ),
    ]
    results = client.hybrid_search(
        COLLECTION,
        reqs,
        ranker=RRFRanker(k=60),
        limit=top_k,
        output_fields=["doc_id", "category", "text"],
    )
    rows = []
    for hit in results[0]:
        entity = hit.get("entity", {}) or {}
        rows.append(
            {
                "chunk_id": hit.get("chunk_id") or entity.get("chunk_id"),
                "score": hit.get("distance"),
                "doc_id": entity.get("doc_id") or hit.get("doc_id"),
                "category": entity.get("category") or hit.get("category"),
                "text": entity.get("text") or hit.get("text"),
            }
        )
    return rows


def main() -> None:
    chunks = [
        {
            "chunk_id": "c1",
            "doc_id": "番茄炒蛋",
            "source": "dishes/vegetable_dish/番茄炒蛋.md",
            "category": "素菜",
            "text": "番茄切块，鸡蛋打散。热锅凉油，先炒鸡蛋盛出，再炒番茄出汁，放回鸡蛋，加盐和糖调味。",
        },
        {
            "chunk_id": "c2",
            "doc_id": "番茄炒蛋",
            "source": "dishes/vegetable_dish/番茄炒蛋.md",
            "category": "素菜",
            "text": "食材：番茄2个、鸡蛋3个、盐、糖。番茄炒蛋先炒鸡蛋，再炒番茄，最后合炒。",
        },
        {
            "chunk_id": "c3",
            "doc_id": "红烧肉",
            "source": "dishes/meat_dish/红烧肉.md",
            "category": "荤菜",
            "text": "五花肉切块焯水，炒糖色，加姜片、八角、生抽、老抽、冰糖，小火炖一小时。",
        },
    ]

    embedder = Embedder()
    vectors = embedder.embed([c["text"] for c in chunks])
    dim = vectors.shape[1]

    # 注意：Milvus Lite 的 uri 是一个目录，不是单个文件。
    # 真实项目用持久化路径：uri=str(ROOT / "milvus" / "howtocook.db")
    # 注意：Milvus Lite 的本地服务在进程退出前会一直占着目录锁，
    # 所以这里不在进程内清理，每次运行开头重建即可（milvus/ 应加入 .gitignore）。
    db_dir = ROOT / "milvus" / "demo.db"
    if db_dir.exists():
        shutil.rmtree(db_dir)
    client = MilvusClient(uri=str(db_dir))
    try:
        create_collection(client, dim)
        rows = [
            {
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "source": chunk["source"],
                "category": chunk["category"],
                "text": chunk["text"],
                "dense": vector.tolist(),
            }
            for chunk, vector in zip(chunks, vectors)
        ]
        client.insert(COLLECTION, rows)
        print(f"已插入 {len(rows)} 个 chunk，dim={dim}")

        for question, kwargs in (
            ("番茄炒蛋怎么做", {}),
            ("番茄炒蛋怎么做", {"category": "荤菜"}),
        ):
            suffix = "（filter category == 荤菜）" if kwargs else ""
            print(f"\nhybrid_search({question!r}){suffix}")
            for row in hybrid_search(client, embedder, question, **kwargs):
                print(f"  {row['score']:.4f}  {row['doc_id']}  {row['text'][:28]}...")

        print('\nquery: doc_id == "番茄炒蛋"')
        for row in client.query(
            COLLECTION, filter='doc_id == "番茄炒蛋"', output_fields=["chunk_id", "text"]
        ):
            print(f"  {row['chunk_id']}  {row['text'][:28]}...")

        client.delete(COLLECTION, filter='doc_id == "番茄炒蛋"')
        print('\n删除 doc_id == "番茄炒蛋" 后：')
        for row in hybrid_search(client, embedder, "番茄炒蛋怎么做"):
            print(f"  {row['score']:.4f}  {row['doc_id']}  {row['text'][:28]}...")

        new_text = "红烧肉：五花肉焯水后加冰糖炒色，加生抽、老抽、八角和热水，小火慢炖。"
        print("\nupsert: 更新 c3 文本")
        client.upsert(
            COLLECTION,
            [
                {
                    "chunk_id": "c3",
                    "doc_id": "红烧肉",
                    "source": "dishes/meat_dish/红烧肉.md",
                    "category": "荤菜",
                    "text": new_text,
                    "dense": embedder.embed([new_text])[0].tolist(),
                }
            ],
        )
        for row in hybrid_search(client, embedder, "红烧肉怎么做"):
            print(f"  {row['score']:.4f}  {row['doc_id']}  {row['text'][:28]}...")
    finally:
        client.close()


if __name__ == "__main__":
    main()
