from rag.models import Document
from pathlib import Path
from rag.models import Chunk
from rag.hash_map import hash_map
class Chunker:

    def split(self, doc: Document) -> list[Chunk]:
        import uuid
        
        file_path = doc.metadata.get("source", None)
        if file_path:
            file_path = Path(file_path)
        chunks = []
        if isinstance(file_path, Path) and file_path.suffix == ".md":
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
                    metadata={**chunk.metadata, "chunk_id": chunk_id},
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
            langchain_chunks = splitter.split_documents(doc.content)
            for chunk in langchain_chunks:
                chunk_id = str(uuid.uuid4())
                chunk_entity = Chunk(
                    content=chunk.page_content,
                    metadata={**chunk.metadata, "chunk_id": chunk_id},
                )
                hash_map.id_to_chunk_map.update({chunk_id: chunk_entity})
                hash_map.child_to_parent_map.update({chunk_id: doc.metadata.get("doc_id")})
                chunks.append(chunk_entity)
        return chunks