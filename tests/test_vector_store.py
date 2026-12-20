
from rag.stores.vector_store import VectorStore
from test_embedder import test_embedder
from rag.models import Chunk
def test_vector_store():
    vectorstore = VectorStore()
    vectorstore.add(test_embedder(), Chunk(content="你好呀呀呀呀呀", metadata={"source": "12345", "chunk_id": "114514"}))
    vectorstore.save()
    def load_chunk():
        
        import pickle
        with open(vectorstore.index_path/"chunk.pkl", "rb") as f:
            chunks = pickle.load(f)
        return chunks
    
    assert vectorstore._chunks == load_chunk()
