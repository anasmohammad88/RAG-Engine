from sentence_transformers import CrossEncoder

class Reranker:
    """ Reranks retrieved documents using a CrossEncoder model """
    def __init__(self, model_name):
        self.model = CrossEncoder(model_name)
        
    def rerank(self, query, documents, top_k=3):
        """
        Rerank retrieved documents.
        
        Args:
            query: User question.
            documents: Retrieved documents from vector search.
            top_k: Number of documents to return.
        Returns:
            Top-k reranked documents.
        """
        pairs = [(query, doc.text) for doc in documents]
        scores = self.model.predict(pairs)
        ranked = sorted( zip(documents, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[:top_k]]