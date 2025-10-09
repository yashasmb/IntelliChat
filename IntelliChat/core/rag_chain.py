from langchain.llms import OpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# WARNING: This is a template for wiring LangChain RetrievalQA with a custom retriever

PROMPT = """
You are an expert assistant. Use the provided context to answer the user's question. 
If the answer is not contained in the context, say "I don't know".

Context:
{context}

Question: {question}
"""


def build_chain(retriever):
    """
    Build a RetrievalQA chain using a custom retriever.

    Args:
        retriever: A retriever object with a `get_relevant_documents` method.

    Returns:
        RetrievalQA: A LangChain QA chain ready for use.
    """
    # Initialize LLM
    llm = OpenAI(temperature=0)

    # Create prompt template
    prompt = PromptTemplate(
        input_variables=['context', 'question'],
        template=PROMPT
    )

    # Build RetrievalQA chain
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type='stuff',  # you can also use 'map_reduce' or 'refine'
        retriever=retriever,
        return_source_documents=True
    )

    return qa
