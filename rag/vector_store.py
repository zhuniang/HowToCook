from dataclasses import dataclass, field
from numpy.typing import NDArray
import faiss
from pathlib import Path
from rag.models import Chunk
import jieba
from rank_bm25 import BM25Okapi
@dataclass
class VectorStore:
    index_path: str | Path = "./index"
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

        if not self.faiss_index:
            self.faiss_index = faiss.IndexFlatIP(self.dim)
        self.faiss_index.add(embedding)
        self._chunks.append(chunk.content)
        chunk.metadata.update({"embedding": embedding})
        self._metadata.append(chunk.metadata)
        
    def save(self) -> None:
        import pickle, json
        faiss.write_index(self.faiss_index, str(self.index_path/"faiss.index"))
        with open(self.index_path/"chunk.pkl", "wb") as f:
            pickle.dump(self._chunks, f)
        with open(self.index_path/"metadata.json", "w", encoding="utf-8") as f:
            json.dump(self._metadata, f, ensure_ascii=False)
        
    def load(self) -> bool:
        import pickle, json
        faiss_path = self.index_path/"faiss.index"
        chunks_path = self.index_path/"chunk.pkl"
        metadata_path = self.index_path/"metadata.json"
        if not(faiss_path.exists() and chunks_path.exists() and metadata_path.exists()):
            return False
        self.faiss_index = faiss.read_index(str(faiss_path))
        with open(chunks_path, "rb") as f:
            self._chunks = pickle.load(f)
        with open(metadata_path, "r", encoding="utf-8") as f:
            self._metadata = json.load(f)
        
        return True

    def _build_bm25_index(self,) -> None:
        if not self._chunks:
            print("请先初始化Chunks")
            return 
        tokened_corpus = [list(jieba.cut(chunk_content)) for chunk_content in self._chunks]
        self.bm25_index = BM25Okapi(tokened_corpus)






