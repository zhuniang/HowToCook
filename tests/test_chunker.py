from rag.chunker import Chunker
from rag.models import Document
from rag.hash_map import hash_map
from pathlib import Path
chunker = Chunker()
file_path = "D:\\projects\\HowToCook\\dishes\\meat_dish\\奥尔良风味烤鸡腿\\奥尔良风味烤鸡腿.md"
doc = Document(
    content=Path(file_path).read_text(encoding="utf-8"),
    metadata={"source": file_path, "doc_id": "114514"}
)
def test_chunker():
   
    for chunk in chunker.split(doc):
        print(chunk,end="\n\n")
    print("id_to_chunk_map:")
    print(hash_map.id_to_chunk_map)
    print("child_to_parent_map:")
    print(hash_map.child_to_parent_map)
