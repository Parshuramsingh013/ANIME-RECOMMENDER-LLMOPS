# import os
# from typing import Optional

from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

from src.prompt_template import get_anime_prompt


class AnimeRecommender:
    """Recommend anime titles using retrieved context and an LLM."""

    def __init__(self, retriever, api_key: str, model_name: str):
        self.retriever = retriever
        self.prompt: PromptTemplate = get_anime_prompt()

        if not api_key or not ChatGroq:
            raise RuntimeError(
                "Groq API key and provider must be configured."
            )

        self.llm = ChatGroq(model=model_name, api_key=api_key, temperature=0)

    def get_recommendation(self, query: str) -> str:
        # Adjust retriever logic to use Chroma's interface
        if hasattr(self.retriever, "search"):
            # Specify the search_type argument for the search method
            docs = self.retriever.search(query, search_type="similarity")
        else:
            raise RuntimeError("Retriever does not support 'search'.")

        context = "\n\n".join(doc.page_content for doc in docs)
        prompt_text = self.prompt.format(context=context, question=query)

        response = self.llm.invoke(prompt_text) if hasattr(self.llm, "invoke") else self.llm(prompt_text)

        return response if isinstance(response, str) else getattr(response, "content", str(response))
