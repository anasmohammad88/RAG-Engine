from chromadb import PersistentClient
import uuid

from config import Config
from engine.embedder import Embedder

class ChromaStore:
    """
    Wrapper around ChromaDB responsible for storing and retrieving
    document embeddings.
    """
    def __init__(self, embedder:Embedder):
        """ Initialize the ChromaDB client, collection and embedder """
        
        self.embedder = embedder
        self.client = PersistentClient(path=Config.CHROMA_DB_PATH)
        try:
            self.collection = self.client.get_collection("rag_engine")
        except:
            self.collection = self.client.create_collection("rag_engine")
        
    def add_documents(self, chunks):
        """
        Embed and store document chunks within ChromaDB.

        Each chunk receives:
            - A unique identifier
            - Its original text content
            - A dense vector embedding
            - Associated metadata
        """
        text = [chunk.page_content  for chunk in chunks]
        embeds_list = self.embedder.embed_documents(chunks)
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [chunk.metadata for chunk in chunks]
        
        self.collection.add(ids=ids,documents=text, embeddings=embeds_list, metadatas=metadatas)

    def similarity_search(self, query:str, k: int = 5):
        """
        Retrieve the top-k most semantically similar document chunks
        for a given query.
        
        Returns Chroma query results containing:
            - Retrieved documents
            - Metadata
            - Distances/similarity scores
        """
        query_embedding = self.embedder.embed_query(query)
        return self.collection.query(query_embeddings=[query_embedding], n_results=k)