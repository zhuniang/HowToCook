from sentence_transformers import  CrossEncoder
from dataclasses import dataclass, field
from numpy.typing import NDArray
@dataclass
class CrossEncoderRerank:
    rerank_model_name: str = "BAAI/bge-reranker-base"
    rerank_api_key: str | None = None
    rerank_base_url: str | None = None
    cross_encoder: CrossEncoder = field(init=False)
    def __post_init__(self):
        self.cross_encoder = CrossEncoder(self.rerank_model_name)
    def cross_encoder_rerank(self, question: str, doc_content_list: list[str]) -> NDArray:
        pairs = [(question, d) for d in doc_content_list]
        socore_list = self.cross_encoder.predict(pairs)
        return socore_list