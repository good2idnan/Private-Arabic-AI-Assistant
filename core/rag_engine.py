import os
import logging
from typing import List, Dict, Any, Optional
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.chains import create_history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_experimental.text_splitter import SemanticChunker
from sentence_transformers import CrossEncoder

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

class RAGEngine:
    """
    The brain of the Private AI Assistant. 
    Handles bilingual ingestion, hybrid search, and conversational memory.
    """
    def __init__(self, model_name: str = "llama3.3", embedding_model: str = "nomic-embed-text"):
        # 1. Models Setup
        self.embeddings = OllamaEmbeddings(model=embedding_model)
        self.llm = ChatOllama(model=model_name, temperature=0)
        
        # 2. Multilingual Re-ranker (BAAI/bge-reranker-v2-m3)
        # Note: In production, you might want to cache this model
        self.reranker = CrossEncoder('BAAI/bge-reranker-v2-m3')
        
        self.vector_db = None
        self.hybrid_retriever = None
        self.qa_chain = None
        self.history_retriever = None

    def process_documents(self, texts: List[str]):
        """Processes provided strings into a Hybrid Search Index."""
        logger.info(f"Ingesting {len(texts)} chunks...")
        
        # Semantic Splitting
        semantic_splitter = SemanticChunker(self.embeddings, breakpoint_threshold_type="percentile")
        chunks = semantic_splitter.create_documents(texts)
        
        # 1. Vector Store (In-memory for this simple demo, persistent in production)
        self.vector_db = Chroma.from_documents(chunks, self.embeddings)
        vector_retriever = self.vector_db.as_retriever(search_kwargs={"k": 10})
        
        # 2. BM25 (Keyword) Retriever
        bm25_retriever = BM25Retriever.from_documents(chunks)
        bm25_retriever.k = 10
        
        # 3. Hybrid Ensemble
        self.hybrid_retriever = EnsembleRetriever(
            retrievers=[vector_retriever, bm25_retriever],
            weights=[0.4, 0.6] # BM25 weight is higher for better keyword match in Arabic
        )
        
        self._initialize_chains()

    def _initialize_chains(self):
        """Initializes the conversation chains."""
        # History-aware retrieval prompt
        context_prompt = ChatPromptTemplate.from_messages([
            ("system", "Given a chat history and the latest user question (Arabic or English), reformulate it as a standalone question."),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        
        self.history_retriever = create_history_aware_retriever(self.llm, self.hybrid_retriever, context_prompt)
        
        # Final answer generation prompt
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", """
            You are a helpful assistant responding in the language of the user question.
            Use the context provided to answer accurately. 
            If the answer is not in the context, say you don't know politely.
            
            Context:
            {context}"""),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        
        self.qa_chain = create_stuff_documents_chain(self.llm, qa_prompt)

    def generate_response(self, query: str, history: List[Any]) -> str:
        """Retrieves, re-ranks, and generates an answer."""
        if not self.qa_chain:
            return "Please upload documents first to start the engine."
            
        # 0. Greeting Detection (Bypass RAG for speed)
        greetings = ["hello", "hi", "hey", "مرحباً", "اهلا", "السلام عليكم", "صباح الخير", "مساء الخير"]
        if any(greet in query.lower() for greet in greetings):
            logger.info("Greeting detected. Bypassing RAG...")
            response = self.llm.invoke(history + [HumanMessage(content=query)])
            return response.content if hasattr(response, 'content') else str(response)

        # 1. Hybrid Retrieval
        logger.info(f"Searching for: {query}")
        initial_docs = self.history_retriever.invoke({"input": query, "chat_history": history})
        
        # 2. Multilingual Re-ranking (Cross-Encoder)
        if initial_docs:
            logger.info(f"Re-ranking {len(initial_docs)} documents...")
            pairs = [[query, doc.page_content] for doc in initial_docs]
            scores = self.reranker.predict(pairs)
            reranked = sorted(zip(initial_docs, scores), key=lambda x: x[1], reverse=True)[:3]
            top_docs = [doc for doc, score in reranked]
        else:
            top_docs = []
            
        # 3. Final Generation
        logger.info("Generating final answer...")
        response = self.qa_chain.invoke({
            "input": query,
            "chat_history": history,
            "context": top_docs
        })
        
        # Ensure return is a string (create_stuff_documents_chain returns string/dict)
        return response if isinstance(response, str) else response.get("output_text", str(response))
