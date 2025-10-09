from typing import List
import os


class EmbeddingProvider:
    """
    A wrapper class for generating embeddings using OpenAI or SentenceTransformers.
    """

    def __init__(self, provider: str = "openai", model: str = None):
        """
        Initialize the embedding provider.

        Args:
            provider (str): Either "openai" or "sbert".
            model (str): Model name. Defaults to "text-embedding-3-small" for OpenAI
                         and "all-MiniLM-L6-v2" for SBERT.
        """
        self.provider = provider
        self.model = model

        if provider == "openai":
            # Ensure OPENAI_API_KEY is set in environment variables
            import openai
        elif provider == "sbert":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model or "all-MiniLM-L6-v2")
        else:
            raise ValueError("Provider must be either 'openai' or 'sbert'.")

    def embed(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.

        Args:
            texts (List[str]): List of input strings to embed.

        Returns:
            List[List[float]]: List of embedding vectors.
        """
        if self.provider == "openai":
            import openai
            resp = openai.Embedding.create(
                input=texts,
                model=self.model or "text-embedding-3-small"
            )
            return [r['embedding'] for r in resp['data']]
        else:
            # SBERT
            return self.model.encode(texts, show_progress_bar=False)
