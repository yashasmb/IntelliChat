
import streamlit as st
from core.embedding import EmbeddingProvider
from core.vectorstore import FaissStore

# Page configuration
st.set_page_config(page_title='IntelliChat - RAG Demo')
st.title('IntelliChat — RAG Demo')

# User inputs
index_dir = st.text_input('FAISS index dir', 'data/faiss_index')
provider = st.selectbox('Embedding provider', ['openai', 'sbert'])

# Load FAISS index
if st.button('Load Index'):
    # Initialize embedding provider
    emb = EmbeddingProvider(provider=provider)
    
    # TODO: Load FAISS index
    # Example: store = FaissStore(dim=..., index_path=index_dir)
    # store.load()
    
    st.success('Index loaded (demo)')

# Query input
query = st.text_input('Ask a question about the uploaded docs')
if st.button('Ask') and query:
    st.info('Running retrieval...')

    # TODO: 1. Embed the query
    # query_emb = emb.embed([query])[0]

    # TODO: 2. Search FAISS index
    # results = store.search(query_emb)

    # TODO: 3. Build prompt and call LLM
    # chain = build_chain(store)  # your RetrievalQA chain
    # answer = chain.run(query)

    st.write('Answer (demo): This is where a generated answer would appear.')
