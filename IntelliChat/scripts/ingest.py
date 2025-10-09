import os
import argparse
from core.embedding import EmbeddingProvider
from core.vectorstore import FaissStore
from scripts.utils import read_pdf, chunk_text


def ingest_folder(folder: str, provider: str = 'openai', out_dir: str = 'data/faiss_index'):
    """
    Ingest all PDF files from a folder, chunk their text, generate embeddings,
    and store them in a FAISS index with metadata.

    Args:
        folder (str): Path to the folder containing PDF files.
        provider (str): Embedding provider, e.g., 'openai' or 'sbert'.
        out_dir (str): Directory to save FAISS index and metadata.
    """
    os.makedirs(out_dir, exist_ok=True)
    texts = []
    metadatas = []

    # Read PDFs and chunk text
    for fname in os.listdir(folder):
        if fname.lower().endswith('.pdf'):
            content = read_pdf(os.path.join(folder, fname))
            chunks = chunk_text(content)
            for i, c in enumerate(chunks):
                texts.append(c)
                metadatas.append({'source': fname, 'chunk': i})

    # Generate embeddings
    emb = EmbeddingProvider(provider=provider)
    embeddings = emb.embed(texts)

    # Initialize FAISS store
    dim = len(embeddings[0])
    store = FaissStore(dim=dim, index_path=out_dir)
    store.add(embeddings, metadatas)
    store.save()
    print(f"✅ Ingested {len(texts)} chunks from PDFs in '{folder}'.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Ingest PDFs into FAISS index")
    parser.add_argument('--docs', required=True, help="Folder containing PDF files")
    parser.add_argument('--out', default='data/faiss_index', help="Output directory for FAISS index")
    parser.add_argument('--provider', default='openai', help="Embedding provider: openai or sbert")
    args = parser.parse_args()

    ingest_folder(args.docs, provider=args.provider, out_dir=args.out)
