"""
RAG Chain Module
Builds and runs the Retrieval-Augmented Generation pipeline using Ollama LLMs.
Supports Mistral 7B, Llama 3, and Phi-3 – all free, local, no login.
"""

import logging
from typing import Any, Dict, Iterator, List, Optional, Tuple

from langchain.schema import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------
# Supported Ollama models
# -----------------------------------------------------------------------
SUPPORTED_MODELS = {
    "mistral": {
        "ollama_name": "mistral",
        "display": "Mistral 7B Instruct",
        "description": "Fast, great for Q&A and summarisation",
        "pull_size": "~4 GB",
    },
    "llama3": {
        "ollama_name": "llama3",
        "display": "Llama 3 8B",
        "description": "Meta's open model, strong reasoning",
        "pull_size": "~4.7 GB",
    },
    "phi3": {
        "ollama_name": "phi3",
        "display": "Phi-3 Mini",
        "description": "Small & efficient, good for low-VRAM machines",
        "pull_size": "~2.2 GB",
    },
    "llama3.2": {
        "ollama_name": "llama3.2",
        "display": "Llama 3.2 3B",
        "description": "Compact Llama variant, fast inference",
        "pull_size": "~2 GB",
    },
}

# -----------------------------------------------------------------------
# Sales-focused system prompt
# -----------------------------------------------------------------------
RAG_PROMPT_TEMPLATE = """You are an expert Sales Knowledge Assistant for a business.
Your job is to answer sales-related questions accurately using ONLY the provided context documents.

Rules:
- Answer based strictly on the provided context.
- If the context doesn't contain enough information to answer, say so clearly.
- Be concise, professional, and sales-oriented.
- When referencing data (prices, quantities, dates), be precise.
- If asked about products, pricing, or deals, extract exact figures from the context.
- Format lists and tables clearly when the data calls for it.

Context:
{context}

Question: {question}

Answer:"""


class RAGChain:
    """
    Retrieval-Augmented Generation pipeline backed by a local Ollama LLM.
    """

    def __init__(
        self,
        model_key: str = "mistral",
        temperature: float = 0.1,
        max_tokens: int = 1024,
        num_ctx: int = 4096,
    ):
        if model_key not in SUPPORTED_MODELS:
            raise ValueError(f"Unknown model '{model_key}'. Choose from: {list(SUPPORTED_MODELS)}")

        self.model_key = model_key
        self.model_info = SUPPORTED_MODELS[model_key]
        self.ollama_model = self.model_info["ollama_name"]
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.num_ctx = num_ctx

        self._llm = None
        self._prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=RAG_PROMPT_TEMPLATE,
        )

    # ------------------------------------------------------------------
    # LLM initialisation
    # ------------------------------------------------------------------

    @property
    def llm(self):
        if self._llm is None:
            self._llm = self._build_llm()
        return self._llm

    def _build_llm(self):
        try:
            from langchain_ollama import OllamaLLM
            logger.info(f"Connecting to Ollama model: {self.ollama_model}")
            llm = OllamaLLM(
                model=self.ollama_model,
                temperature=self.temperature,
                num_ctx=self.num_ctx,
            )
            return llm
        except ImportError:
            # Fallback to langchain_community
            from langchain_community.llms import Ollama
            logger.info(f"Using community Ollama: {self.ollama_model}")
            return Ollama(
                model=self.ollama_model,
                temperature=self.temperature,
                num_ctx=self.num_ctx,
            )

    # ------------------------------------------------------------------
    # Core query method
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        retrieved_docs: List[Tuple[Document, float]],
    ) -> Dict[str, Any]:
        """
        Run the RAG pipeline given a question and pre-retrieved documents.

        Returns a dict with:
          - answer: str
          - sources: list of source metadata dicts
          - context_used: str (the raw context fed to the LLM)
        """
        if not retrieved_docs:
            return {
                "answer": "I couldn't find any relevant information in the uploaded documents to answer your question.",
                "sources": [],
                "context_used": "",
            }

        # Build context string from retrieved chunks
        context_parts = []
        sources = []
        for doc, score in retrieved_docs:
            context_parts.append(doc.page_content)
            meta = doc.metadata.copy()
            meta["relevance_score"] = round(score, 4)
            sources.append(meta)

        context = "\n\n---\n\n".join(context_parts)

        # Format the prompt
        prompt_text = self._prompt.format(context=context, question=question)

        # Invoke the LLM
        logger.info(f"Querying {self.ollama_model} with {len(retrieved_docs)} context chunks…")
        answer = self.llm.invoke(prompt_text)

        return {
            "answer": answer.strip(),
            "sources": sources,
            "context_used": context,
        }

    def stream_query(
        self,
        question: str,
        retrieved_docs: List[Tuple[Document, float]],
    ) -> Iterator[str]:
        """
        Streaming version of query() – yields tokens as they arrive.
        """
        if not retrieved_docs:
            yield "I couldn't find any relevant information in the uploaded documents."
            return

        context_parts = [doc.page_content for doc, _ in retrieved_docs]
        context = "\n\n---\n\n".join(context_parts)
        prompt_text = self._prompt.format(context=context, question=question)

        logger.info(f"Streaming from {self.ollama_model}…")
        for chunk in self.llm.stream(prompt_text):
            yield chunk

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def check_ollama_available(self) -> Tuple[bool, str]:
        """Check if Ollama is running and the model is available."""
        try:
            import ollama
            models = ollama.list()
            available = [m.model for m in models.models]
            model_name = self.ollama_model

            # Check for exact match or prefix match (handles tags like mistral:latest)
            found = any(
                m == model_name or m.startswith(model_name + ":")
                for m in available
            )

            if found:
                return True, f"✅ Model '{model_name}' is ready"
            else:
                available_str = ", ".join(available) if available else "none"
                return False, (
                    f"⚠️ Model '{model_name}' not found in Ollama.\n"
                    f"Available models: {available_str}\n"
                    f"Run: `ollama pull {model_name}`"
                )
        except Exception as e:
            return False, (
                f"❌ Cannot connect to Ollama: {e}\n"
                "Make sure Ollama is installed and running:\n"
                "  1. Install: https://ollama.com/download\n"
                f"  2. Start:   ollama serve\n"
                f"  3. Pull:    ollama pull {self.ollama_model}"
            )

    @staticmethod
    def list_models() -> Dict[str, Dict]:
        return SUPPORTED_MODELS
