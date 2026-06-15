from langchain.schema import Document
from sentence_transformers import SentenceTransformer

class Embedder:
    """
    Handles text embedding generation using a SentenceTransformer model.

    This class is responsible for converting document chunks and user
    queries into dense vector representations that can be stored and
    searched within the vector database.
    """
    def __init__(self, model_name:str):
        self.embed_model = SentenceTransformer(model_name)
        
    def embed_documents(self, chunks: list[Document])-> list[list[float]]:
        """ Generate embeddings for document chunks """
        texts = [chunk.page_content for chunk in chunks]
        return self.embed_model.encode(texts, convert_to_numpy=True, normalize_embeddings=True).tolist()
        
    def embed_query(self, query: str) -> list[float]:
        """ Generate an embedding for a user query """
        return self.embed_model.encode(query, convert_to_numpy=True, normalize_embeddings=True).tolist()
    
    