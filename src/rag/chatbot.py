from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

class MusicTutorChatbot:
    def __init__(self, model_name="qwen2.5:7b"):
        self.llm = ChatOllama(model=model_name, temperature=0.2)
        
        system_prompt = (
            "You are an expert music theory tutor and piano teacher. "
            "Use the provided context, which contains structural information about a piece of sheet music, "
            "to answer the user's question accurately. "
            "If the answer is not in the context, use your general music theory knowledge but mention that "
            "it is not explicitly in the current score. Keep your answers concise, helpful, and encouraging. "
            "IMPORTANT: Always answer in the exact same language as the user's question.    \n\n"
            "Context: {context}\n\n"
            "Question: {input}"
        )
        self.prompt = PromptTemplate.from_template(system_prompt)
        
    def get_qa_chain(self, vector_store):
        """
        Creates a conversational retrieval chain using the provided vector store.
        """
        retriever = vector_store.as_retriever(search_kwargs={"k": 5})
        combine_docs_chain = create_stuff_documents_chain(self.llm, self.prompt)
        retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)
        return retrieval_chain

    def get_answer(self, query: str, qa_chain) -> str:
        """
        Queries the QA chain and returns the response.
        """
        response = qa_chain.invoke({"input": query})
        return response["answer"]
