from dataclasses import dataclass

@dataclass
class RetrievedDocument:
    text: str
    source: str
    page: int