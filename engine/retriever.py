from config import Config
from engine.models import RetrievedDocument
from engine.reranker import Reranker


class Retriever:
    def __init__(self):
        self.reranker = Reranker(Config.RERANKER_MODEL)

    def retrieve(self, vector_store, query, retrieval_k: int = 20, rerank_k: int = 3) -> list[str]:
        results = vector_store.similarity_search(query, k=retrieval_k)
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        retrieved_docs = []
        
        for text, metadata in zip(documents, metadatas):
            retrieved_docs.append(RetrievedDocument(text=text, source=metadata.get("source", "Unknown"), page=metadata.get("page", -1)))
            
        # return self.reranker.rerank( query=query, documents=retrieved_docs, top_k=rerank_k)
        return retrieved_docs[:rerank_k]