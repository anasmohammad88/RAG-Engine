from config import Config
from engine.chunker import Chunker
from engine.document_loader import DocumentLoader
from engine.llm_client import LLMClient
from engine.rag_pipeline import RAGPipeline
from engine.retriever import Retriever
from engine.vector_store import ChromaStore


def main():
    """ Main  pipeline """
    
    rag = RAGPipeline()
    rag.ingest(Config.PDF_PATH)
    
    print("Processing the Question!")
    result = rag.query("What is Deloiite a New Hire Orientation?")
    print("\nAnswer:\n")
    print(result["answer"])
    print("\nSources:")
    for source in result["sources"]:
        print("-", source)
    
if __name__ == "__main__":
        main()
    
    