from rag.chunker import Chunker
from rag.models import Document
from pathlib import Path
chunker = Chunker()
file_path = "D:\\projects\\HowToCook\\dishes\\meat_dish\\奥尔良风味烤鸡腿\\奥尔良风味烤鸡腿.md"
doc = Document(
    content=Path(file_path).read_text(encoding="utf-8"),
    doc_id="114514",
    metadata={"source": file_path}
)
def test_chunker():
   
    print(chunker.split(doc))
