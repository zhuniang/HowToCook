from dataclasses import dataclass, field
from rag.models import Document
from pathlib import Path
from rag.hash_map import hash_map
@dataclass
class DocumentParser:
    parse_dict: dict = field(init=False)
    def __post_init__(self):
        self.parse_dict={
            ".md": self.txt_parser,
            ".pdf": self.pdf_parser,
            ".txt": self.txt_parser,
        }

    def parser(self, file_path: str) -> list[Document]:
        path = Path(file_path)
        support_suffix = ("md", "pdf", "txt")
        documents = []
        for suffix in support_suffix: 
            for file in path.rglob("*."+suffix):
                parse_fn = self.parse_dict.get(file.suffix, self.txt_parser)
                documents.append(parse_fn(file))
        return documents

    def txt_parser(self, file_path: Path) -> Document:
        import uuid
        try:
            content = ""
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            if not content:
                print("File is null")
        except Exception as e:
            raise(ValueError(f"Fail to read file. The reason is {e}"))
        doc_id = str(uuid.uuid4())
        doc =  Document(
            content=content,
            metadata={"source": file_path, "doc_id": doc_id},
        )
        hash_map.id_to_doc_map.update({doc_id: doc})
        return doc

    def pdf_parser(self, file_path: Path) -> Document:
        from langchain_community.document_loaders import UnstructuredPDFLoader
        import uuid
        file_name = file_path.name
        print(file_name)
        loader = UnstructuredPDFLoader(
            file_name, mode="single", strategy="fast",
        )
        content = loader.load()[0].page_content
        doc_id = str(uuid.uuid4())
        doc =  Document(
            content=content,
            metadata={"source": file_path, "doc_id": doc_id},
        )
        hash_map.id_to_doc_map.update({doc_id: doc})
        return doc
