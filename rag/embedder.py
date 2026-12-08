from sentence_transformers import SentenceTransformer
from dataclasses import dataclass, field
from numpy.typing import NDArray
@dataclass
class Embedder:
    model_name: str = "BAAI/bge-base-zh-v1.5"
    embedding_api_key: str | None = None
    embedding_base_url: str | None = None
    _model: SentenceTransformer = field(init=False)
    def __post_init__(self):
        self._model = SentenceTransformer(self.model_name)
    def embed(self, text: str) -> NDArray:
        return self._model.encode(inputs=text,normalize_embeddings=True)
        
