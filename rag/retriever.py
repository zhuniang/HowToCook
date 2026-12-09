"""根据用户输入的question返回切片，多路召回 → RRF → 精排 top-N → MMR去重 → child_to_parent映射返回doc"""
from rag.models import Document, Chunk
from rag.vector_store import VectorStore
from rag.hash_map import hash_map
from numpy.typing import NDArray
from cross_encoder_rerank import CrossEncoderRerank
import numpy as np
class Retriever:

    def __init__(self, top_k: int):
        self.child_to_parent_dict: dict = {}
        self.top_k: int = top_k
        
        
    def retrieve(self, question: str, question_embedding: NDArray, vectorstore: VectorStore, crossencoderrerank: CrossEncoderRerank) -> list[Document]:
        coarse_id_list = self._rrf(question=question, question_embedding=question_embedding, vectorstore=vectorstore)
        coarse_chunk_content_list: list[str] = [hash_map.id_to_chunk_map[id].content for id in coarse_id_list]
        cross_score_list = crossencoderrerank.cross_encoder_rerank(question=question, doc_content_list=coarse_chunk_content_list)
        reranked_id_list = sorted(coarse_id_list, key=lambda x: cross_score_list[x], reverse=True)
        final_chunk_id_list = _mmr()
        final_doc_id_list = [hash_map.child_to_parent_map[chunk_id] for chunk_id in final_chunk_id_list]
        final_doc_list = [hash_map.id_to_doc_map[doc_id] for doc_id in final_doc_id_list]
        return final_doc_list

    def _mmr(self, ) -> list[str]:

        """formula: λ * question_score - (1-λ) * select_score"""
        
        
        pass
    def _rrf(self, question: str, question_embedding: NDArray, vectorstore: VectorStore, c: int = 60) -> list[str]:
        """formula: ∑(1/(rank+c)), usually c=60"""
        bi_idx_list = self._bi_encoder(question_embedding=question_embedding, vectorstore=vectorstore, k=self.top_k*3)
        bm25_idx_list = self._bm25_search(question=question, vectorstore=vectorstore, top_k=self.top_k*3)
        bi_chunk_id_list = [vectorstore._metadata[idx].get("chunk_id") for idx in bi_idx_list]
        bm25_chunk_id_list = [vectorstore._metadata[idx].get("chunk_id") for idx in bm25_idx_list]
        score_dict = {}
        for i, bi_chunk_id in enumerate(bi_chunk_id_list, 1):
            score_dict[bi_chunk_id] += 1/(i + c)
        for i, bm25_chunk_id in enumerate(bm25_chunk_id_list, 1):
            score_dict[bm25_chunk_id] += 1/(i + c)
        return sorted(score_dict.keys(), key= lambda x: x[1], reverse=True)


    def _bi_encoder(self, question_embedding: NDArray, vectorstore: VectorStore, k: int) -> list[int]:
        coarse_score, coarse_idx = vectorstore.faiss_index.search(question_embedding, k)
        return [idx for idx in coarse_idx[0]]


    def _bm25_search(self, question: str, vectorstore: VectorStore, top_k: int) -> list[int]:
        import jieba
        tokened_query = list(jieba.cut(question))
        score_list = vectorstore.bm25_index.get_scores(tokened_query)
        res_arg_list = np.argsort(score_list)[::-1][:top_k]
        return [idx for idx in res_arg_list]

