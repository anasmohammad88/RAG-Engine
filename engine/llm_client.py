import ollama

from config import Config


class LLMClient:
    """
    Wrapper around the LLM used by the RAG pipeline.

    Responsible for:
    - Building the final prompt
    - Injecting retrieved context
    - Returning the generated answer
    """
    def __init__(self):
        self.model_name = Config.LLM_MODEL

    def generate(self, context, question):
        """
        Generate an answer using retrieved context.

        Args:
            context: Retrieved document text.
            question: User question.

        Returns:
            Generated answer.
        """
        
        prompt = f"""
        You are a retrieval-based assistant.

        Rules:
        1. Use ONLY the provided context.
        2. Do NOT use outside knowledge.
        3. Answer using the retrieved context even if it is only partially relevant.
        4. Do NOT state that information is missing unless the retrieved context is completely unrelated.
        
        Context: {context}
        Question: {question}
        Answer:
        """
        response = ollama.chat(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}]
        )
        
        return response["message"]["content"]