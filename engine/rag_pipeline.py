from langchain.schema import Document
from config import Config
from engine.chunker import Chunker
from engine.document_loader import DocumentLoader
from engine.embedder import Embedder
from engine.llm_client import LLMClient
from engine.retriever import Retriever
from engine.vector_store import ChromaStore

class RAGPipeline:
    def __init__(self):
        self.loader = DocumentLoader()
        self.chunker = Chunker(Config.CHUNK_SIZE, Config.CHUNK_OVERLAP)
        self.embedder = Embedder(Config.EMBEDDING_MODEL)
        self.vector_store = ChromaStore(self.embedder )
        self.retriever = Retriever()
        self.llm = LLMClient()
    
    def ingest(self, data_path):
        if self.vector_store.collection.count() == 0:
            docs = self.loader.load(data_path)
            print("Documents Loaded")
            chunks = self.chunker.split(docs)
            self.vector_store.add_documents(chunks)
            print("Chroma Stored")
        
    def query(self, question): 
        results = self.retriever.retrieve(self.vector_store, question, Config.TOP_K, Config.RERANK_TOP_K)
        context = "\n\n".join(doc.text for doc in results)
        answer = self.llm.generate(context, question)
        sources = []
        for doc in results:
            source = doc.source
            page = doc.page
            citation = f"{source} (page {page})"

            if citation not in sources:
                sources.append(citation)
        
        return {"answer": answer, "sources": sources}