"""Retriever 集成测试：真实 bge-base-zh-v1.5 向量检索 + bge-reranker-base 精排。

首次运行会从 HuggingFace Hub 下载两个模型（约 1.5GB），可先准备：

    set HF_HOME=D:\\path\\to\\hf_cache      # 指定缓存目录（可选）
    set HF_HUB_OFFLINE=1                    # 模型已缓存时可离线运行

若直连 HuggingFace 失败，可设置 HTTP_PROXY / HTTPS_PROXY 或 HF_ENDPOINT 镜像。
"""
from __future__ import annotations

import numpy as np
import pytest

from rag.cross_encoder_rerank import CrossEncoderRerank
from rag.embedder import Embedder
from rag.hash_map import hash_map
from rag.models import Chunk, Document
from rag.retriever import Retriever
from rag.stores.vector_store import VectorStore

QUESTION = "红烧肉怎么做才好吃"

DOC_CONTENTS = {
    "d1": "家常红烧肉：五花肉焯水后炒糖色，小火慢炖，肥而不腻。",
    "d2": "清蒸鲈鱼：鱼肉鲜嫩，蒸八分钟即可。",
    "d3": "番茄炒蛋：酸甜下饭，十分钟搞定。",
    "d4": "慢炖五花肉：炒糖色、小火收汁，和红烧肉做法很像。",
}

# chunk_id -> (内容, 父文档 id, chunk 顺序即 faiss / BM25 下标顺序)
# c1 与问题语义最接近；c4 是 c1 的近重复（同菜谱，不同文档），用来观察 MMR 的多样性惩罚。
CHUNKS = {
    "c1": ("红烧肉的做法：五花肉切块冷水下锅焯水，加冰糖炒糖色，小火慢炖一小时，最后大火收汁。", "d1"),
    "c2": ("清蒸鲈鱼：鲈鱼处理干净后铺上姜丝，水开后大火蒸八分钟，淋蒸鱼豉油。", "d2"),
    "c3": ("番茄炒蛋：番茄切块，鸡蛋打散，先炒鸡蛋再下番茄，加盐和糖调味。", "d3"),
    "c4": ("红烧肉：五花肉切块焯水，炒糖色后小火炖煮，最后收汁。", "d4"),
}


def chunk_ids(vectorstore: VectorStore, idx_list: list[int]) -> list[str]:
    """faiss / BM25 返回的是下标，测试里统一换成 chunk_id 方便断言。"""
    return [vectorstore._metadata[idx]["chunk_id"] for idx in idx_list]


@pytest.fixture(scope="session")
def embedder() -> Embedder:
    """bge-base-zh-v1.5，整个测试会话只加载一次。"""
    return Embedder()


@pytest.fixture(scope="session")
def cross_encoderrerank() -> CrossEncoderRerank:
    """bge-reranker-base，整个测试会话只加载一次。"""
    return CrossEncoderRerank()


@pytest.fixture(scope="session")
def question_embedding(embedder: Embedder) -> np.ndarray:
    """Embedder.embed 返回 (1, dim)，与线上调用保持一致。"""
    return embedder.embed([QUESTION])


@pytest.fixture(autouse=True)
def isolated_hash_map():
    """hash_map 是模块级类属性，必须在用例之间隔离。"""
    for mapping in (hash_map.id_to_chunk_map, hash_map.child_to_parent_map, hash_map.id_to_doc_map):
        mapping.clear()
    yield
    for mapping in (hash_map.id_to_chunk_map, hash_map.child_to_parent_map, hash_map.id_to_doc_map):
        mapping.clear()


@pytest.fixture
def corpus(embedder: Embedder) -> VectorStore:
    """用真实 bge 向量建 4 条 chunk 的 VectorStore。

    Retriever 只读内存里的 faiss / BM25 索引，不调用 save()/load()，
    所以 index_path 指向已存在的当前目录即可，不会落盘。
    """
    vectorstore = VectorStore(index_path=".")

    for doc_id, content in DOC_CONTENTS.items():
        hash_map.id_to_doc_map[doc_id] = Document(metadata={"doc_id": doc_id}, content=content)

    embeddings = embedder.embed([content for content, _ in CHUNKS.values()])
    for (chunk_id, (content, doc_id)), chunk_embedding in zip(CHUNKS.items(), embeddings):
        chunk = Chunk(metadata={"chunk_id": chunk_id}, content=content)
        # VectorStore.add 会把 embedding 存进 metadata["embedding"]，形状与 Embedder 一致: (1, dim)
        vectorstore.add(chunk_embedding.reshape(1, -1), chunk)
        hash_map.id_to_chunk_map[chunk_id] = chunk
        hash_map.child_to_parent_map[chunk_id] = doc_id

    vectorstore._build_bm25_index()
    return vectorstore


# ---------------------------------------------------------------------------
# 模型本身：真实 bge 向量
# ---------------------------------------------------------------------------
def test_embedder_returns_normalized_bge_vectors(embedder: Embedder):
    embedding = embedder.embed([QUESTION])

    assert embedding.shape == (1, 768)  # bge-base-zh-v1.5 的维度
    assert np.linalg.norm(embedding[0]) == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# _bi_encoder：bge 语义召回
# ---------------------------------------------------------------------------
def test_bi_encoder_ranks_most_similar_chunk_first(corpus: VectorStore, question_embedding: np.ndarray):
    retriever = Retriever(top_k=2)

    _, idx_list = retriever._bi_encoder(question_embedding, corpus, k=2)

    # 真实 bge 下「红烧肉的做法」与问题最接近，c4 次之
    assert chunk_ids(corpus, idx_list) == ["c1", "c4"]


def test_bi_encoder_accepts_1d_or_2d_query(corpus: VectorStore, question_embedding: np.ndarray):
    retriever = Retriever(top_k=2)

    _, idx_list_2d = retriever._bi_encoder(question_embedding, corpus, k=2)
    _, idx_list_1d = retriever._bi_encoder(question_embedding.ravel(), corpus, k=2)

    assert chunk_ids(corpus, idx_list_2d) == chunk_ids(corpus, idx_list_1d)


def test_bi_encoder_ignores_faiss_padding_when_k_exceeds_corpus(corpus: VectorStore, question_embedding: np.ndarray):
    retriever = Retriever(top_k=3)  # k = 9 > 4 条语料，faiss 会用 -1 补齐

    _, idx_list = retriever._bi_encoder(question_embedding, corpus, k=retriever.top_k * 3)

    assert len(idx_list) == len(CHUNKS)
    assert set(idx_list) == set(range(len(CHUNKS)))


# ---------------------------------------------------------------------------
# _bm25_search：关键词召回
# ---------------------------------------------------------------------------
def test_bm25_search_ranks_keyword_chunk_first(corpus: VectorStore):
    retriever = Retriever(top_k=2)

    idx_list = retriever._bm25_search("鲈鱼 姜丝", corpus, top_k=2)

    assert chunk_ids(corpus, idx_list)[0] == "c2"


# ---------------------------------------------------------------------------
# _rrf：两路 rank 融合
# ---------------------------------------------------------------------------
def test_rrf_scores_match_formula(corpus: VectorStore, question_embedding: np.ndarray):
    retriever = Retriever(top_k=2)
    c = 60

    fused = retriever._rrf("红烧肉", question_embedding, corpus, c=c)

    # 用同样的两路召回结果独立复算 ∑1/(rank+c)，验证加分与排序键
    _, bi_idx_list = retriever._bi_encoder(question_embedding, corpus, k=retriever.top_k * 3)
    bm25_idx_list = retriever._bm25_search("红烧肉", corpus, top_k=retriever.top_k * 3)

    expected: dict[str, float] = {}
    for rank, idx in enumerate(bi_idx_list, 1):
        cid = corpus._metadata[idx]["chunk_id"]
        expected[cid] = expected.get(cid, 0.0) + 1 / (rank + c)
    for rank, idx in enumerate(bm25_idx_list, 1):
        cid = corpus._metadata[idx]["chunk_id"]
        expected[cid] = expected.get(cid, 0.0) + 1 / (rank + c)

    assert fused == sorted(expected, key=expected.__getitem__, reverse=True)


def test_rrf_returns_each_candidate_once(corpus: VectorStore, question_embedding: np.ndarray):
    retriever = Retriever(top_k=2)

    fused = retriever._rrf("红烧肉", question_embedding, corpus)

    assert len(fused) == len(set(fused))
    assert set(fused) == set(CHUNKS)


# ---------------------------------------------------------------------------
# _mmr：相关性 / 多样性权衡
# ---------------------------------------------------------------------------
def test_mmr_first_pick_is_most_similar_to_question(corpus: VectorStore, question_embedding: np.ndarray):
    retriever = Retriever(top_k=2)

    picked = retriever._mmr(question_embedding, list(CHUNKS))

    # 与实现一致：先 clip 掉负值，再算内积
    query = np.clip(np.ravel(question_embedding), 0.0, None)
    similarities = {
        chunk_id: float(np.clip(np.ravel(hash_map.id_to_chunk_map[chunk_id].metadata["embedding"]), 0.0, None) @ query)
        for chunk_id in CHUNKS
    }
    assert picked[0] == max(similarities, key=similarities.__getitem__)


def test_mmr_returns_unique_ids_and_respects_top_k(corpus: VectorStore, question_embedding: np.ndarray):
    picked = Retriever(top_k=2)._mmr(question_embedding, list(CHUNKS))
    assert len(picked) == 2
    assert len(picked) == len(set(picked))

    picked = Retriever(top_k=10)._mmr(question_embedding, list(CHUNKS))  # top_k 大于候选数
    assert len(picked) == len(CHUNKS)
    assert len(picked) == len(set(picked))


def test_mmr_trades_relevance_for_diversity(corpus: VectorStore, question_embedding: np.ndarray):
    candidates = list(CHUNKS)

    relevant = Retriever(top_k=2)
    relevant.mmr_lambda = 0.7
    picks_relevant = relevant._mmr(question_embedding, candidates)

    diverse = Retriever(top_k=2)
    diverse.mmr_lambda = 0.0
    picks_diverse = diverse._mmr(question_embedding, candidates)

    assert picks_relevant[0] == picks_diverse[0] == "c1"
    # λ 大时偏向问题相关度，近重复的 c4 进入前二
    assert "c4" in picks_relevant
    # λ = 0 时只看多样性，与 c1 近乎重复的 c4 被更不相似的 chunk 挤掉
    assert "c4" not in picks_diverse


def test_mmr_returns_empty_for_empty_candidates(question_embedding: np.ndarray):
    assert Retriever(top_k=2)._mmr(question_embedding, []) == []


# ---------------------------------------------------------------------------
# retrieve：粗排 → 精排 → MMR → 父文档
# ---------------------------------------------------------------------------
def test_retrieve_maps_chunks_to_parent_documents(
    corpus: VectorStore, question_embedding: np.ndarray, cross_encoderrerank: CrossEncoderRerank
):
    retriever = Retriever(top_k=2)

    documents = retriever.retrieve(QUESTION, question_embedding, corpus, cross_encoderrerank)

    # MMR 选出 c1、c4，各自映射回父文档 d1、d4
    assert [document.metadata["doc_id"] for document in documents] == ["d1", "d4"]
    assert documents[0].content == DOC_CONTENTS["d1"]
    assert documents[1].content == DOC_CONTENTS["d4"]


def test_retrieve_respects_top_k(
    corpus: VectorStore, question_embedding: np.ndarray, cross_encoderrerank: CrossEncoderRerank
):
    documents = Retriever(top_k=1).retrieve(QUESTION, question_embedding, corpus, cross_encoderrerank)

    assert [document.metadata["doc_id"] for document in documents] == ["d1"]


class RecordingCrossEncoderRerank:
    """包一层真实 reranker，记录 retrieve 传进来的候选，验证精排确实被调用。"""

    def __init__(self, inner: CrossEncoderRerank):
        self._inner = inner
        self.calls: list[tuple[str, list[str]]] = []

    def cross_encoder_rerank(self, question: str, doc_content_list: list[str]) -> np.ndarray:
        self.calls.append((question, list(doc_content_list)))
        return self._inner.cross_encoder_rerank(question=question, doc_content_list=doc_content_list)


def test_retrieve_uses_cross_encoder_rerank(
    corpus: VectorStore, question_embedding: np.ndarray, cross_encoderrerank: CrossEncoderRerank
):
    spy = RecordingCrossEncoderRerank(cross_encoderrerank)
    retriever = Retriever(top_k=2)

    retriever.retrieve(QUESTION, question_embedding, corpus, spy)

    fused = retriever._rrf(QUESTION, question_embedding, corpus)
    question_seen, scored_contents = spy.calls[0]
    assert question_seen == QUESTION
    assert scored_contents == [CHUNKS[chunk_id][0] for chunk_id in fused]


def test_reranker_scores_relevant_chunk_higher(cross_encoderrerank: CrossEncoderRerank):
    scores = cross_encoderrerank.cross_encoder_rerank(
        QUESTION, [CHUNKS["c1"][0], CHUNKS["c2"][0]]
    )

    assert len(scores) == 2
    assert scores[0] > scores[1]
    assert scores[0] > 0.5  # 相关 chunk 的精排概率应明显偏高
