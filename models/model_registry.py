# Feature Store Integration with MLflow Model Registry

import logging
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import json
import pickle
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class Feature:
    """Feature definition"""
    name: str
    entity_id: str
    value: float
    timestamp: str
    version: int

class FeatureStore:
    """
    Feature store for ML pipelines:
    - Feature definitions and catalog
    - Real-time and batch feature retrieval
    - Feature versioning and monitoring
    """
    
    def __init__(self, snowflake_client=None):
        """Initialize feature store"""
        
        self.snowflake_client = snowflake_client
        self.feature_definitions = {}
        self.feature_cache = {}
    
    def register_feature(
        self,
        name: str,
        entity: str,
        description: str,
        computation_fn: callable,
        tags: Optional[List[str]] = None
    ):
        """Register a feature definition"""
        
        feature_def = {
            "name": name,
            "entity": entity,
            "description": description,
            "computation_fn": computation_fn,
            "tags": tags or [],
            "created_at": datetime.now().isoformat(),
            "version": 1
        }
        
        self.feature_definitions[name] = feature_def
        logger.info(f"Registered feature: {name}")
    
    def compute_features(
        self,
        entity_id: str,
        features: List[str],
        as_of_date: Optional[str] = None
    ) -> Dict[str, float]:
        """
        Compute features for entity
        
        Args:
            entity_id: Entity identifier
            features: List of feature names
            as_of_date: Historical date for time-travel
        
        Returns:
            Feature vector as dictionary
        """
        
        feature_vector = {}
        
        for feature_name in features:
            if feature_name not in self.feature_definitions:
                logger.warning(f"Feature {feature_name} not found")
                continue
            
            # Try cache first
            cache_key = f"{entity_id}:{feature_name}:{as_of_date}"
            if cache_key in self.feature_cache:
                feature_vector[feature_name] = self.feature_cache[cache_key]
                continue
            
            # Compute feature
            feature_def = self.feature_definitions[feature_name]
            try:
                value = feature_def['computation_fn'](entity_id, as_of_date)
                feature_vector[feature_name] = value
                
                # Cache result
                self.feature_cache[cache_key] = value
                
            except Exception as e:
                logger.error(f"Failed to compute {feature_name}: {str(e)}")
                feature_vector[feature_name] = None
        
        return feature_vector
    
    def get_feature_catalog(self) -> Dict[str, Any]:
        """Get feature catalog"""
        
        catalog = {}
        for name, definition in self.feature_definitions.items():
            catalog[name] = {
                "description": definition['description'],
                "entity": definition['entity'],
                "tags": definition['tags'],
                "created_at": definition['created_at']
            }
        
        return catalog

class MLflowModelRegistry:
    """MLflow integration for model versioning and serving"""
    
    def __init__(self, artifact_location: str = "/mnt/mlflow", tracking_uri: str = None):
        """Initialize MLflow registry"""
        
        try:
            import mlflow
            
            self.mlflow = mlflow
            
            if tracking_uri:
                mlflow.set_tracking_uri(tracking_uri)
            
            logger.info("MLflow initialized")
        except ImportError:
            logger.warning("mlflow not installed")
            raise
    
    def log_model(
        self,
        model: Any,
        model_name: str,
        artifact_path: str = "model",
        metrics: Dict[str, float] = None,
        params: Dict[str, Any] = None
    ):
        """Log model to MLflow"""
        
        try:
            self.mlflow.set_experiment(model_name)
            
            with self.mlflow.start_run():
                # Log parameters
                if params:
                    self.mlflow.log_params(params)
                
                # Log metrics
                if metrics:
                    self.mlflow.log_metrics(metrics)
                
                # Log model
                self.mlflow.sklearn.log_model(model, artifact_path)
                
                logger.info(f"Model {model_name} logged to MLflow")
                
        except Exception as e:
            logger.error(f"Failed to log model: {str(e)}")
            raise
    
    def load_production_model(self, model_name: str):
        """Load production model from registry"""
        
        try:
            client = self.mlflow.tracking.MlflowClient()
            
            # Get latest production version
            versions = client.get_latest_versions(model_name)
            production_version = next(
                (v for v in versions if v.current_stage == "Production"),
                None
            )
            
            if not production_version:
                raise ValueError(f"No production version for {model_name}")
            
            model_uri = f"models:/{model_name}/Production"
            model = self.mlflow.sklearn.load_model(model_uri)
            
            logger.info(f"Loaded production model: {model_name}")
            return model
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
    
    def transition_model(
        self,
        model_name: str,
        version: int,
        stage: str  # "Staging", "Production", "Archived"
    ):
        """Transition model to new stage"""
        
        try:
            client = self.mlflow.tracking.MlflowClient()
            client.transition_model_version_stage(
                name=model_name,
                version=version,
                stage=stage
            )
            
            logger.info(f"Transitioned {model_name} v{version} to {stage}")
            
        except Exception as e:
            logger.error(f"Failed to transition model: {str(e)}")
            raise

class ModelEvaluation:
    """Evaluate model performance"""
    
    @staticmethod
    def evaluate_retrieval(retrieved_docs: List[str], relevant_docs: List[str]) -> Dict[str, float]:
        """Evaluate retrieval quality"""
        
        # Precision@10
        retrieved_set = set(retrieved_docs[:10])
        relevant_set = set(relevant_docs)
        
        precision = len(retrieved_set & relevant_set) / len(retrieved_set) if retrieved_set else 0
        recall = len(retrieved_set & relevant_set) / len(relevant_set) if relevant_set else 0
        f1 = 2 * (precision * recall) / (precision + recall) if precision + recall > 0 else 0
        
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
    
    @staticmethod
    def evaluate_embeddings(embeddings: List[List[float]]) -> Dict[str, float]:
        """Evaluate embedding quality"""
        
        import numpy as np
        
        embeddings = np.array(embeddings)
        
        # Check dimensionality
        dimensions = embeddings.shape[1]
        
        # Check sparsity
        sparsity = np.sum(embeddings == 0) / embeddings.size
        
        # Check mean magnitude
        magnitudes = np.linalg.norm(embeddings, axis=1)
        mean_magnitude = np.mean(magnitudes)
        
        return {
            "dimensions": dimensions,
            "sparsity": sparsity,
            "mean_magnitude": mean_magnitude
        }
