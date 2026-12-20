from rag.models import Document
from pathlib import Path
from rag.models import Chunk
from rag.hash_map import hash_map
class Chunker:

    def split(self, doc: Document) -> list[Chunk]:
        import uuid
        
        source = doc.metadata.get("source", None)
        # source 可能是 Path，也可能是 str（测试里直接传字符串），统一成 Path
        file_path = Path(source) if source else None
        chunks = []
        if file_path is not None and file_path.suffix == ".md":
            from langchain_text_splitters import MarkdownHeaderTextSplitter
            headers_to_split_on = [
                ("#", "h1"),
                ("##", "h2"),
                ("###", "h3"),
            ]
            splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on, strip_headers=False)
            langchain_chunks = splitter.split_text(doc.content)
            for chunk in langchain_chunks:
                chunk_id = str(uuid.uuid4())
                chunk_entity = Chunk(
                    content=chunk.page_content,
                    metadata={
                        **chunk.metadata,
                        "chunk_id": chunk_id,
                        "source": str(source) if source else "",
                        "doc_id": doc.metadata.get("doc_id"),
                    },
                )
                hash_map.id_to_chunk_map.update({chunk_id: chunk_entity})
                hash_map.child_to_parent_map.update({chunk_id: doc.metadata.get("doc_id")})
                chunks.append(chunk_entity)
        else :
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            splitter = RecursiveCharacterTextSplitter(
                chunk_size = 150,
                chunk_overlap = 50,
                separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
                keep_separator=True,
                add_start_index=True,
                length_function=len,
            )
            # doc.content 是 str，只能用 split_text；split_documents 要求 Document 列表
            langchain_chunks = splitter.split_text(doc.content)
            for chunk in langchain_chunks:
                chunk_id = str(uuid.uuid4())
                chunk_entity = Chunk(
                    content=chunk.page_content,
                    metadata={
                        **chunk.metadata,
                        "chunk_id": chunk_id,
                        "source": str(source) if source else "",
                        "doc_id": doc.metadata.get("doc_id"),
                    },
                )
                hash_map.id_to_chunk_map.update({chunk_id: chunk_entity})
                hash_map.child_to_parent_map.update({chunk_id: doc.metadata.get("doc_id")})
                chunks.append(chunk_entity)
        return chunks