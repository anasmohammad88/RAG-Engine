from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

class DocumentLoader:
    """
    Loads PDF documents from a directory and returns
    a collection of document objects containing text
    content and metadata.

    Metadata includes information such as source file
    name and page number, which can later be used for
    retrieval and citation.
    """
    def load(self, data_path: str)-> list[Document]:
        """
        Load all PDF files from the specified directory.

        Args:
            data_path: Path containing PDF documents.

        Returns:
            List of document objects. Each document contains:
                - page_content: Extracted text
                - metadata: Source information (file, page, etc.)
            Ex: Document(
                        page_content="vacation policy...",
                        metadata={"source": "policy.pdf", "page": 4}
                        )
        """
        documents = []
        pdf_files = Path(data_path).glob("*.pdf")

        for file in pdf_files:
            print("Loading", file )
            loader = PyPDFLoader(str(file))
            documents.extend(loader.load())

        return documents