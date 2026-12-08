from dataclasses import dataclass

@dataclass
class Chunk:
    metadata: dict
    content: str

@dataclass
class Document:
    metadata: dict
    content: str
