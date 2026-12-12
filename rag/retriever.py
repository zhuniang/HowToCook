"""根据用户输入的question返回切片，多路召回 → RRF → 精排 top-N → MMR去重 → child_to_parent映射返回doc"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from rag.hash_map import hash_map
from rag.models import Document, Chunk
from rag.vector_store import VectorStore

if TYPE_CHECKING:
    # 只用于类型标注：避免 import Retriever 时加载 sentence_transformers / CrossEncoder
    from rag.cross_encoder_rerank import CrossEncoderRerank


class Retriever:

    def __init__(self, top_k: int):
        self.child_to_parent_dict: dict = {}
        self.top_k: int = top_k
        self.mmr_lambda: float = 0.7
        
    def retrieve(self, question: str, question_embedding: NDArray, vectorstore: VectorStore, crossencoderrerank: CrossEncoderRerank) -> list[Document]:
        coarse_id_list = self._rrf(question=question, question_embedding=question_embedding, vectorstore=vectorstore)
        coarse_chunk_content_list: list[str] = [hash_map.id_to_chunk_map[id].content for id in coarse_id_list]
        cross_score_list = crossencoderrerank.cross_encoder_rerank(question=question, doc_content_list=coarse_chunk_content_list)
        # cross_score_list 与 coarse_id_list 按下标一一对应，按精排分数重排 chunk_id
        reranked_id_list = [
            chunk_id
            for chunk_id, _ in sorted(
                zip(coarse_id_list, cross_score_list), key=lambda pair: pair[1], reverse=True
            )
        ]
        final_chunk_id_list = self._mmr(question_embedding=question_embedding, reranked_id_list=reranked_id_list)
        final_doc_id_list = [hash_map.child_to_parent_map[chunk_id] for chunk_id in final_chunk_id_list]
        final_doc_list = [hash_map.id_to_doc_map[doc_id] for doc_id in final_doc_id_list]
        return final_doc_list

    def _mmr(self, question_embedding: NDArray, reranked_id_list: list[str], ) -> list[str]:
        """formula: λ * question_score - (1-λ) * select_score"""
        if not reranked_id_list:
            return []
        # VectorStore.add 存的是 (1, dim)，统一压平成 (n, dim)
        reranked_similarity_list: list[NDArray] = [
            np.ravel(hash_map.id_to_chunk_map[id].metadata["embedding"]) for id in reranked_id_list
        ]
        reranked_doc_id: list[str] = [hash_map.child_to_parent_map[chunk_id] for chunk_id in reranked_id_list]
        embs: NDArray = np.asarray(reranked_similarity_list, dtype=np.float32)
        q: NDArray = np.ravel(np.asarray(question_embedding, dtype=np.float32))
        cosine_similarity_with_question: NDArray = embs @ q
        mutual_cosine_similarity: NDArray = embs @ embs.T
        selected: list[int] = []
        blocked_idx_list: list = []
        doc_id_map: dict[str, list] = {}
        for i, doc_id in enumerate(reranked_doc_id):
            if not doc_id_map.get(doc_id):
                doc_id_map[doc_id] = [i]
            else:
                doc_id_map[doc_id].append(i)

        # 候选数少于 top_k 时只返回全部候选，并保证不重复选择
        target = min(self.top_k, len(doc_id_map))

        while len(selected) < target:
            if not selected:
                best_idx = int(np.argmax(cosine_similarity_with_question))
            else:
                cosine_similarity_with_selected: NDArray = mutual_cosine_similarity[:, selected].max(axis=1)
                mmr_score = self.mmr_lambda * cosine_similarity_with_question - (1-self.mmr_lambda) * cosine_similarity_with_selected
                mmr_score[blocked_idx_list] = -np.inf
                best_idx = int(np.argmax(mmr_score))
            selected.append(best_idx)
            blocked_idx_list.extend(doc_id_map[reranked_doc_id[best_idx]])
        return [reranked_id_list[idx] for idx in selected]

    def _rrf(self, question: str, question_embedding: NDArray, vectorstore: VectorStore, c: int = 60) -> list[str]:
        """formula: ∑(1/(rank+c)), usually c=60"""
        coarse_score_list, bi_idx_list = self._bi_encoder(question_embedding=question_embedding, vectorstore=vectorstore, k=self.top_k*3)
        bm25_idx_list = self._bm25_search(question=question, vectorstore=vectorstore, top_k=self.top_k*3)
        bi_chunk_id_list = [vectorstore._metadata[idx].get("chunk_id") for idx in bi_idx_list]
        bm25_chunk_id_list = [vectorstore._metadata[idx].get("chunk_id") for idx in bm25_idx_list]
        score_dict = {}

        for i, bi_chunk_id in enumerate(bi_chunk_id_list, 1):
            score_dict[bi_chunk_id] = score_dict.get(bi_chunk_id, 0.0) + 1/(i + c)
        for i, bm25_chunk_id in enumerate(bm25_chunk_id_list, 1):
            score_dict[bm25_chunk_id] = score_dict.get(bm25_chunk_id, 0.0) + 1/(i + c)
        return sorted(score_dict.keys(), key=lambda chunk_id: score_dict[chunk_id], reverse=True)


    def _bi_encoder(self, question_embedding: NDArray, vectorstore: VectorStore, k: int) -> tuple[NDArray, list[int]]:
        if vectorstore.faiss_index is None:
            raise RuntimeError(
                "faiss_index 为 None：索引没有构建成功。"
                "请先调用 Pipeline.build_index()，并确认菜谱目录路径正确。"
            )
        query: NDArray = np.asarray(question_embedding, dtype=np.float32).reshape(1, -1)
        coarse_score, coarse_idx = vectorstore.faiss_index.search(query, k)
        # 结果不足 k 条时 faiss 用 -1 补齐，必须过滤掉
        return coarse_score, [int(idx) for idx in coarse_idx[0] if idx >= 0]


    def _bm25_search(self, question: str, vectorstore: VectorStore, top_k: int) -> list[int]:
        import jieba
        if vectorstore.bm25_index is None:
            raise RuntimeError(
                "bm25_index 为 None：请先调用 VectorStore._build_bm25_index()"
                "（Pipeline.build_index 会自动构建）。"
            )
        tokened_query = list(jieba.cut(question))
        score_list = vectorstore.bm25_index.get_scores(tokened_query)
        res_arg_list = np.argsort(score_list)[::-1][:top_k]
        return [idx for idx in res_arg_list]

