# Embedding Service with Vector Database Integration

import os
import logging
from typing import List, Dict, Any, Optional
import numpy as np
from dataclasses import dataclass
import json
from datetime import datetime
import hashlib

logger = logging.getLogger(__name__)

@dataclass
class EmbeddingModel:
    """Embedding model configuration"""
    name: str
    dimension: int
    max_tokens: int
    cost_per_1k_tokens: float

class EmbeddingService:
    """
    Production-grade embedding service with:
    - Multi-model support
    - Batch processing
    - Caching for cost optimization
    - Quality monitoring
    """
    
    # Supported models
    MODELS = {
        "text-embedding-ada-002": EmbeddingModel("text-embedding-ada-002", 1536, 8192, 0.02),
        "text-embedding-3-small": EmbeddingModel("text-embedding-3-small", 1536, 8192, 0.02),
        "text-embedding-3-large": EmbeddingModel("text-embedding-3-large", 3072, 8192, 0.13),
    }
    
    def __init__(
        self,
        model: str = "text-embedding-ada-002",
        api_key: Optional[str] = None,
        cache_enabled: bool = True
    ):
        """Initialize embedding service"""
        
        if model not in self.MODELS:
            raise ValueError(f"Model {model} not supported")
        
        self.model = self.MODELS[model]
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.cache_enabled = cache_enabled
        self.embedding_cache = {}
        self.metrics = {
            "total_texts": 0,
            "cached_hits": 0,
            "api_calls": 0,
            "total_tokens": 0,
            "total_cost": 0.0
        }
    
    def embed_text(self, text: str) -> List[float]:
        """
        Embed a single text
        
        Args:
            text: Text to embed
        
        Returns:
            List of float values representing embedding
        """
        # Check cache
        if self.cache_enabled:
            cache_key = self._get_cache_key(text)
            if cache_key in self.embedding_cache:
                self.metrics['cached_hits'] += 1
                return self.embedding_cache[cache_key]['embedding']
        
        # Call embedding API
        embedding = self._call_embedding_api([text])[0]
        
        # Cache result
        if self.cache_enabled:
            self.embedding_cache[cache_key] = {
                'embedding': embedding,
                'timestamp': datetime.now().isoformat()
            }
        
        self.metrics['total_texts'] += 1
        return embedding
    
    def embed_texts(
        self,
        texts: List[str],
        batch_size: int = 100
    ) -> List[List[float]]:
        """
        Embed multiple texts with batching
        
        Args:
            texts: List of texts to embed
            batch_size: Batch size for API calls
        
        Returns:
            List of embeddings
        """
        embeddings = []
        uncached_texts = []
        uncached_indices = []
        
        # Check cache for each text
        for idx, text in enumerate(texts):
            if self.cache_enabled:
                cache_key = self._get_cache_key(text)
                if cache_key in self.embedding_cache:
                    embeddings.append(self.embedding_cache[cache_key]['embedding'])
                    self.metrics['cached_hits'] += 1
                    continue
            
            uncached_texts.append(text)
            uncached_indices.append(idx)
            embeddings.append(None)  # Placeholder
        
        # Embed uncached texts in batches
        if uncached_texts:
            uncached_embeddings = self._embed_batch(uncached_texts, batch_size)
            
            for idx, embedding in zip(uncached_indices, uncached_embeddings):
                embeddings[idx] = embedding
                
                if self.cache_enabled:
                    cache_key = self._get_cache_key(uncached_texts[uncached_texts.index(texts[idx])])
                    self.embedding_cache[cache_key] = {
                        'embedding': embedding,
                        'timestamp': datetime.now().isoformat()
                    }
        
        self.metrics['total_texts'] += len(texts)
        return embeddings
    
    def _embed_batch(
        self,
        texts: List[str],
        batch_size: int = 100
    ) -> List[List[float]]:
        """Embed texts in batches"""
        
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            batch_embeddings = self._call_embedding_api(batch)
            all_embeddings.extend(batch_embeddings)
            
            # Update metrics
            tokens_in_batch = sum(len(text.split()) for text in batch)
            self.metrics['api_calls'] += 1
            self.metrics['total_tokens'] += tokens_in_batch
            self.metrics['total_cost'] += (tokens_in_batch / 1000) * self.model.cost_per_1k_tokens
        
        return all_embeddings
    
    def _call_embedding_api(self, texts: List[str]) -> List[List[float]]:
        """Call OpenAI embedding API"""
        
        try:
            import openai
            
            response = openai.Embedding.create(
                input=texts,
                model=self.model.name,
                api_key=self.api_key
            )
            
            embeddings = [item['embedding'] for item in response['data']]
            return embeddings
            
        except ImportError:
            logger.warning("openai package not installed. Using dummy embeddings.")
            return [[float(i) for i in range(self.model.dimension)] for _ in texts]
        except Exception as e:
            logger.error(f"API call failed: {str(e)}")
            raise
    
    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text"""
        return hashlib.sha256(text.encode()).hexdigest()
    
    def similarity(
        self,
        embedding1: List[float],
        embedding2: List[float]
    ) -> float:
        """Calculate cosine similarity between embeddings"""
        
        a = np.array(embedding1)
        b = np.array(embedding2)
        
        cos_similarity = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        return float(cos_similarity)
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get service metrics"""
        
        cache_hit_rate = (self.metrics['cached_hits'] / self.metrics['total_texts'] * 100
                         if self.metrics['total_texts'] > 0 else 0)
        
        return {
            **self.metrics,
            'cache_hit_rate': cache_hit_rate,
            'avg_cost_per_text': (self.metrics['total_cost'] / self.metrics['total_texts']
                                 if self.metrics['total_texts'] > 0 else 0)
        }
    
    def clear_cache(self):
        """Clear embedding cache"""
        self.embedding_cache.clear()
        logger.info("Embedding cache cleared")

class VectorDBClient:
    """Vector database client for Pinecone"""
    
    def __init__(
        self,
        api_key: str,
        index_name: str = "documents",
        environment: str = "us-west1-gcp"
    ):
        """Initialize Pinecone client"""
        
        try:
            import pinecone
            
            pinecone.init(api_key=api_key, environment=environment)
            self.index = pinecone.Index(index_name)
            self.embedding_dim = 1536
            
            logger.info(f"Connected to Pinecone index: {index_name}")
        except ImportError:
            logger.warning("pinecone package not installed")
            raise
    
    def upsert_vectors(
        self,
        vectors: List[tuple],
        namespace: str = "default"
    ):
        """
        Upsert vectors to index
        
        Args:
            vectors: List of (id, embedding, metadata) tuples
            namespace: Namespace for multi-tenancy
        """
        
        try:
            self.index.upsert(vectors=vectors, namespace=namespace)
            logger.info(f"Upserted {len(vectors)} vectors to namespace: {namespace}")
        except Exception as e:
            logger.error(f"Upsert failed: {str(e)}")
            raise
    
    def retrieve_similar(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        namespace: str = "default",
        filter: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Retrieve similar vectors
        
        Args:
            query_embedding: Vector to search for
            top_k: Number of results
            namespace: Namespace to search in
            filter: Metadata filter
        
        Returns:
            List of similar vectors with metadata
        """
        
        try:
            results = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                namespace=namespace,
                include_metadata=True,
                filter=filter
            )
            
            return results['matches']
        except Exception as e:
            logger.error(f"Retrieval failed: {str(e)}")
            raise
