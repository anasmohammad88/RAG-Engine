
from langchain.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class Chunker:
    """
    Splits documents into smaller overlapping chunks suitable for
    embedding generation and vector database indexing.

    Chunking is a critical step in Retrieval-Augmented Generation (RAG)
    systems because Large Language Models have limited context windows.
    Breaking large documents into smaller semantic units improves
    retrieval accuracy and reduces irrelevant context during inference.

    This implementation uses LangChain's RecursiveCharacterTextSplitter,
    which recursively attempts to split text on natural boundaries such as
    paragraphs, sentences, and whitespace before falling back to character
    boundaries.
    """
    def __init__(self, chunk_size = 1000, chunk_overlap=100):
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap= chunk_overlap)
        
    def split(self, documents) -> list[Document]:
        """
        Split a collection of documents into smaller chunks.
        Args: documents:
            List of LangChain Document objects to be split.

        Returns:
            List[Document]:
                A flattened list of chunked documents ready for
                embedding generation and indexing in the vector store.
        """
        return self.splitter.split_documents(documents)