# RAG (Retrieval-Augmented Generation) Pipeline

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import json
from datetime import datetime

logger = logging.getLogger(__name__)

@dataclass
class RetrievedDocument:
    """Retrieved document with metadata"""
    id: str
    content: str
    similarity_score: float
    source: str
    metadata: Dict[str, Any]

class RAGPipeline:
    """
    Production-grade RAG pipeline:
    1. Retrieval: Find relevant documents
    2. Reranking: Score documents
    3. Context assembly: Merge documents
    4. Prompt engineering: Build context-aware prompts
    5. Generation: Call LLM
    6. Caching: Cache responses
    """
    
    def __init__(
        self,
        embedding_service,
        vector_db_client,
        llm_client,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-12-v2",
        cache_enabled: bool = True
    ):
        """Initialize RAG pipeline"""
        
        self.embedding_service = embedding_service
        self.vector_db_client = vector_db_client
        self.llm_client = llm_client
        self.reranker_model = reranker_model
        self.cache_enabled = cache_enabled
        self.response_cache = {}
        self.metrics = {
            "total_queries": 0,
            "cache_hits": 0,
            "avg_retrieval_time": 0,
            "avg_generation_time": 0
        }
    
    def retrieve_and_generate(
        self,
        query: str,
        top_k: int = 5,
        context_window_tokens: int = 4000,
        temperature: float = 0.7
    ) -> str:
        """
        End-to-end RAG: retrieve documents and generate response
        
        Args:
            query: User query
            top_k: Number of documents to retrieve
            context_window_tokens: Max tokens for context
            temperature: LLM temperature (0-1)
        
        Returns:
            Generated response
        """
        
        # Check cache
        if self.cache_enabled:
            cache_key = self._get_cache_key(query)
            if cache_key in self.response_cache:
                logger.info(f"Cache hit for query: {query[:50]}...")
                self.metrics['cache_hits'] += 1
                return self.response_cache[cache_key]
        
        # Step 1: Retrieve documents
        retrieved_docs = self._retrieve_documents(query, top_k)
        
        # Step 2: Rerank documents
        reranked_docs = self._rerank_documents(query, retrieved_docs)
        
        # Step 3: Assemble context
        context = self._assemble_context(reranked_docs, context_window_tokens)
        
        # Step 4: Build prompt
        prompt = self._build_prompt(query, context)
        
        # Step 5: Generate response
        response = self._generate_response(prompt, temperature)
        
        # Cache response
        if self.cache_enabled:
            self.response_cache[cache_key] = response
        
        self.metrics['total_queries'] += 1
        
        return response
    
    def _retrieve_documents(self, query: str, top_k: int) -> List[RetrievedDocument]:
        """Retrieve relevant documents using semantic search"""
        
        # Embed query
        query_embedding = self.embedding_service.embed_text(query)
        
        # Search vector database
        search_results = self.vector_db_client.retrieve_similar(
            query_embedding=query_embedding,
            top_k=top_k,
            filter={"status": {"$eq": "active"}}
        )
        
        # Convert to RetrievedDocument objects
        documents = []
        for result in search_results:
            doc = RetrievedDocument(
                id=result['id'],
                content=result['metadata']['content'],
                similarity_score=result['score'],
                source=result['metadata'].get('source', 'unknown'),
                metadata=result['metadata']
            )
            documents.append(doc)
        
        logger.info(f"Retrieved {len(documents)} documents for query: {query[:50]}...")
        return documents
    
    def _rerank_documents(
        self,
        query: str,
        documents: List[RetrievedDocument],
        top_k: int = 3
    ) -> List[RetrievedDocument]:
        """Rerank documents using cross-encoder model"""
        
        try:
            from sentence_transformers import CrossEncoder
            
            model = CrossEncoder(self.reranker_model)
            
            # Prepare query-document pairs
            pairs = [[query, doc.content] for doc in documents]
            
            # Get scores
            scores = model.predict(pairs)
            
            # Attach scores and sort
            for doc, score in zip(documents, scores):
                doc.similarity_score = float(score)
            
            # Sort by reranked score
            reranked = sorted(documents, key=lambda x: x.similarity_score, reverse=True)[:top_k]
            
            logger.info(f"Reranked to {len(reranked)} documents")
            return reranked
            
        except ImportError:
            logger.warning("sentence-transformers not installed. Using original ranking.")
            return documents[:top_k]
    
    def _assemble_context(
        self,
        documents: List[RetrievedDocument],
        max_tokens: int = 4000
    ) -> str:
        """Assemble context from retrieved documents"""
        
        context_parts = []
        token_count = 0
        
        for i, doc in enumerate(documents):
            # Estimate tokens (1 token ~ 4 characters)
            doc_tokens = len(doc.content) // 4
            
            if token_count + doc_tokens > max_tokens:
                logger.warning(f"Context window exceeded. Using {len(context_parts)} documents.")
                break
            
            context_parts.append(f"Document {i+1} (Relevance: {doc.similarity_score:.2f}):\n{doc.content}")
            token_count += doc_tokens
        
        context = "\n\n---\n\n".join(context_parts)
        return context
    
    def _build_prompt(self, query: str, context: str) -> str:
        """Build prompt with context"""
        
        prompt = f"""You are a helpful AI assistant. Use the provided context to answer the user's question.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""
        return prompt
    
    def _generate_response(self, prompt: str, temperature: float = 0.7) -> str:
        """Generate response using LLM"""
        
        response = self.llm_client.generate(
            prompt=prompt,
            temperature=temperature,
            max_tokens=1000
        )
        
        return response
    
    def _get_cache_key(self, query: str) -> str:
        """Generate cache key"""
        import hashlib
        return hashlib.sha256(query.encode()).hexdigest()
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get pipeline metrics"""
        
        cache_hit_rate = (self.metrics['cache_hits'] / self.metrics['total_queries'] * 100
                         if self.metrics['total_queries'] > 0 else 0)
        
        return {
            **self.metrics,
            'cache_hit_rate': cache_hit_rate
        }

class LLMClient:
    """Client for calling LLMs"""
    
    def __init__(self, model: str = "gpt-4", api_key: Optional[str] = None):
        """Initialize LLM client"""
        
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
    
    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1000
    ) -> str:
        """Generate text using LLM"""
        
        try:
            import openai
            
            response = openai.ChatCompletion.create(
                model=self.model if "gpt" in self.model else f"gpt-{self.model}",
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                api_key=self.api_key
            )
            
            return response['choices'][0]['message']['content']
            
        except ImportError:
            logger.warning("openai package not installed. Returning dummy response.")
            return "This is a dummy response. Please install openai package."
        except Exception as e:
            logger.error(f"LLM generation failed: {str(e)}")
            raise
