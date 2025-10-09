import faiss
import numpy as np
import pickle


class FaissStore:
    """
    Wrapper around FAISS for storing embeddings with metadata.
    """

    def __init__(self, dim: int, index_path: str = None):
        """
        Initialize the FAISS store.

        Args:
            dim (int): Dimension of embeddings.
            index_path (str): Path to save/load the index and metadata.
        """
        self.dim = dim
        self.index_path = index_path
        self.index = faiss.IndexFlatL2(dim)
        self.metadatas = []

    def add(self, embeddings, metadatas):
        """
        Add embeddings and associated metadata to the FAISS index.

        Args:
            embeddings (List[List[float]]): List of embedding vectors.
            metadatas (List[Any]): Corresponding metadata for each embedding.
        """
        arr = np.array(embeddings).astype('float32')
        self.index.add(arr)
        self.metadatas.extend(metadatas)

    def search(self, query_emb, k=5):
        """
        Search the FAISS index with a query embedding.

        Args:
            query_emb (List[float]): Query embedding vector.
            k (int): Number of nearest neighbors to return.

        Returns:
            List[Any]: List of metadata for top-k results.
        """
        arr = np.array([query_emb]).astype('float32')
        D, I = self.index.search(arr, k)
        results = []
        for idx in I[0]:
            if idx < len(self.metadatas):
                results.append(self.metadatas[idx])
        return results

    def save(self):
        """
        Save the FAISS index and metadata to disk.
        """
        if not self.index_path:
            raise ValueError("index_path required to save")
        faiss.write_index(self.index, f"{self.index_path}/index.faiss")
        with open(f"{self.index_path}/metadatas.pkl", "wb") as f:
            pickle.dump(self.metadatas, f)

    def load(self):
        """
        Load the FAISS index and metadata from disk.
        """
        if not self.index_path:
            raise ValueError("index_path required to load")
        self.index = faiss.read_index(f"{self.index_path}/index.faiss")
        with open(f"{self.index_path}/metadatas.pkl", "rb") as f:
            self.metadatas = pickle.load(f)
