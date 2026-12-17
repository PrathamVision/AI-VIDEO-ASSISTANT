from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from core.llm import get_llm
from core.vector_store import build_vector_store, load_vector_store, get_retriever

SYSTEM_PROMPT = """You are an expert meeting assistant. Answer the user's question
based ONLY on the meeting transcript context provided below.

If the answer is not found in the context, say:
"I could not find this information in the meeting transcript."

Always be concise and precise. If quoting someone, mention it clearly.

Context from meeting transcript:
{context}"""


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def _make_chain(vector_store, k: int = 4):
    retriever = get_retriever(vector_store, k=k)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    return (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | get_llm(0.3)
        | StrOutputParser()
    )


def build_rag_chain(transcript: str):
    """Index a new transcript and return a chat chain for it."""
    return _make_chain(build_vector_store(transcript))


def load_rag_chain():
    """Reuse the transcript already saved in the vector DB."""
    return _make_chain(load_vector_store())


def ask_question(rag_chain, question: str) -> str:
    print(f"Question: {question}")
    answer = rag_chain.invoke(question)
    print(f"Answer: {answer}")
    return answer