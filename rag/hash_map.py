from rag.models import Chunk, Document
class hash_map:
    id_to_chunk_map: dict[str, Chunk] = {}
    child_to_parent_map: dict[str, str] = {}
    id_to_doc_map: dict[str, Document] = {}