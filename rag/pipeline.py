from config import Config
from rag.chunker import Chunker
from rag.cross_encoder_rerank import CrossEncoderRerank
from rag.document_parser import DocumentParser
from rag.embedder import Embedder
from rag.genernator import Generater
from rag.retriever import Retriever
from rag.vector_store import VectorStore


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
        self.generater: Generater | None = None

    def build_index(self, force_rebuild: bool = False, file_path: str = "dishes") -> None:
        """强制重建，或者磁盘上没有可用索引时，解析菜谱 → 切块 → 向量化 → 落盘。"""
        if force_rebuild:
            # 复用同一个 index_path，但清空内存里的旧索引，避免重复 add
            self.vectorstore = VectorStore(index_path=self.vectorstore.index_path)
        else:
            if self.vectorstore.load():
                print(f"已从磁盘加载索引：{self.vectorstore.index_path}")
                self.vectorstore._build_bm25_index()
                return

        docs = self.documentparser.parser(file_path=file_path)
        if not docs:
            # 目录写错时 parser 只会静默返回空列表，最后在检索阶段炸成
            # "faiss_index is None"，这里提前给出可读的报错。
            raise FileNotFoundError(
                f"在 {file_path!r} 下没有找到可解析的菜谱文件（.md/.txt/.pdf），"
                "请检查 build_index 的 file_path 参数"
            )

        for doc in docs:
            for chunk in self.chunker.split(doc):
                embedding = self.embedder.embed([chunk.content])
                self.vectorstore.add(embedding=embedding, chunk=chunk)

        self.vectorstore.save()
        print(
            f"索引已保存到 {self.vectorstore.index_path}："
            f"{len(docs)} 篇文档，{len(self.vectorstore._chunks)} 个 chunk"
        )
        self.vectorstore._build_bm25_index()

    def ask(self, question: str) -> str:
        self.config.load_env()
        if not self.config.llm_api_key:
            raise ValueError("请配置llm_api_key")
        if not self.config.llm_base_url:
            raise ValueError("请配置llm_base_url")

        question_embedding = self.embedder.embed([question])
        recipes = self.retriever.retrieve(
            question=question,
            question_embedding=question_embedding,
            vectorstore=self.vectorstore,
            crossencoderrerank=self.crossencoderrerank,
        )

        if self.generater is None:
            self.generater = Generater(
                llm_api_key=self.config.llm_api_key,
                llm_base_url=self.config.llm_base_url,
                # llm_model="Deepseek-v4.1-flash",
            )
        final_answer = self.generater.generate(
            question=question,
            recipes="\n\n".join(doc.content for doc in recipes),
        )
        return final_answer
