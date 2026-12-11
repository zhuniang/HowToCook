from rag.hash_map import hash_map
from rag.models import Document, Chunk
from rag.document_parser import DocumentParser
from rag.chunker import Chunker
from rag.embedder import Embedder
from rag.vector_store import VectorStore
from rag.retriever import Retriever
from rag.genernator import Generater
from config import Config
from rag.cross_encoder_rerank import CrossEncoderRerank
from numpy.typing import NDArray
class Pipeline:
    def __init__(self) -> None:
        self.top_k: int = 3
        self.config = Config()
        self.documentparser = DocumentParser()
        self.chunker = Chunker()
        self.embedder = Embedder()
        self.vectorstore = VectorStore()
        self.crossencoderrerank = CrossEncoderRerank()
        self.retriever = Retriever(top_k=self.top_k)
    def build_index(self, force_rebuild: bool = False, file_path: str = ".index"):
        # from pathlib import Path
        # path = Path(file_path)
        if force_rebuild :
            docs = self.documentparser.parser(file_path=file_path)
            # all_chunks = []
            for doc in docs:
                onedoc_chunks = self.chunker.split(doc)
                for chunk in onedoc_chunks:
                    embedding = self.embedder.embed([chunk.content])
                    self.vectorstore.add(embedding=embedding, chunk=chunk)
                # all_chunks.extend(onedoc_chunks)
            self.vectorstore.save()
        elif not self.vectorstore.load():
            docs = self.documentparser.parser(file_path=file_path)
            # all_chunks = []
            for doc in docs:
                onedoc_chunks = self.chunker.split(doc)
                for chunk in onedoc_chunks:
                    embedding = self.embedder.embed([chunk.content])
                    self.vectorstore.add(embedding=embedding, chunk=chunk)
                # all_chunks.extend(onedoc_chunks)
            self.vectorstore.save()
        self.vectorstore._build_bm25_index()
        
    def ask(self, question: str) -> str:
        self.config.load_env()
        if not self.config.llm_api_key:
            raise(ValueError("请配置llm_api_key"))
        if not self.config.llm_base_url:
            raise(ValueError("请配置llm_api_key"))
        question_embedding = self.embedder.embed([question])
        recipes = self.retriever.retrieve(question=question, question_embedding=question_embedding, vectorstore=self.vectorstore, crossencoderrerank=self.crossencoderrerank)
    
        self.generater = Generater(llm_api_key=self.config.llm_api_key, llm_base_url=self.config.llm_base_url, llm_model="Deepseek-v4.1-flash")
        final_answer = self.generater.generate(question=question, recipes="\n\n".join([doc.content for doc in recipes]))
        return final_answer