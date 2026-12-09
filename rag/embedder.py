from sentence_transformers import SentenceTransformer
from dataclasses import dataclass, field
from numpy.typing import NDArray
@dataclass
class Embedder:
    embedding_model_name: str = "BAAI/bge-base-zh-v1.5"
    embedding_api_key: str | None = None
    embedding_base_url: str | None = None
    bi_encoder: SentenceTransformer = field(init=False)
    def __post_init__(self):
        self.bi_encoder = SentenceTransformer(self.embedding_model_name)
    def embed(self, text: list) -> NDArray:
        return self.bi_encoder.encode(inputs=text,normalize_embeddings=True)
        
