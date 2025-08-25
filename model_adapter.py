"""
Model Adapter for Multi-Agent Framework supporting Google ADK, PyTorch, and HuggingFace models.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Union
import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer
from google.cloud import aiplatform
from loguru import logger
from pydantic import BaseModel, Field

class ModelMetrics(BaseModel):
    """Metrics for model performance monitoring"""
    inference_time: float = 0.0
    memory_used: float = 0.0
    successful_requests: int = 0
    failed_requests: int = 0
    last_error: Optional[str] = None

class ModelConfig(BaseModel):
    """Configuration for model initialization and runtime"""
    model_type: str = Field(..., description="Type of model: 'pytorch', 'huggingface', or 'adk'")
    model_path: str = Field(..., description="Path to model or model identifier")
    model_config: Dict[str, Any] = Field(default_factory=dict)
    resource_limits: Dict[str, Any] = Field(default_factory=lambda: {
        "max_memory": "4G",
        "max_gpu_memory": "2G",
        "timeout": 30
    })

class BaseModelAdapter(ABC):
    """Base class for all model adapters"""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.metrics = ModelMetrics()
        self._model: Any = None
        self._tokenizer: Any = None
        logger.info(f"Initializing {self.__class__.__name__} with config: {config.json()}")

    @abstractmethod
    async def load_model(self) -> None:
        """Load the model into memory"""
        raise NotImplementedError()

    @abstractmethod
    async def unload_model(self) -> None:
        """Unload the model from memory"""
        raise NotImplementedError()

    @abstractmethod
    async def inference(self, input_text: str) -> str:
        """Run inference on input text"""
        raise NotImplementedError()

    def update_metrics(self, start_time: float, success: bool, error: Optional[str] = None) -> None:
        """Update performance metrics"""
        inference_time = time.time() - start_time
        self.metrics.inference_time = inference_time
        self.metrics.memory_used = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        
        if success:
            self.metrics.successful_requests += 1
        else:
            self.metrics.failed_requests += 1
            self.metrics.last_error = error

class PyTorchAdapter(BaseModelAdapter):
    """Adapter for custom PyTorch models"""

    async def load_model(self) -> None:
        try:
            # Load custom PyTorch model
            model_path = Path(self.config.model_path)
            self._model = torch.load(model_path)
            self._model.eval()
            
            # Move to GPU if available
            if torch.cuda.is_available():
                self._model.cuda()
                
            logger.info(f"Successfully loaded PyTorch model from {model_path}")
        except Exception as e:
            logger.error(f"Failed to load PyTorch model: {str(e)}")
            raise

    async def unload_model(self) -> None:
        if self._model is not None:
            # Clear CUDA cache if using GPU
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._model = None
            logger.info("PyTorch model unloaded")

    async def inference(self, input_text: str) -> str:
        if self._model is None:
            raise RuntimeError("Model not loaded")
            
        start_time = time.time()
        try:
            with torch.no_grad():
                # Implementation depends on specific model architecture
                output = self._model(input_text)
                self.update_metrics(start_time, True)
                return output
        except Exception as e:
            self.update_metrics(start_time, False, str(e))
            raise

class HuggingFaceAdapter(BaseModelAdapter):
    """Adapter for HuggingFace Transformer models"""

    async def load_model(self) -> None:
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.config.model_path)
            self._model = AutoModel.from_pretrained(self.config.model_path)
            
            if torch.cuda.is_available():
                self._model.cuda()
                
            logger.info(f"Successfully loaded HuggingFace model {self.config.model_path}")
        except Exception as e:
            logger.error(f"Failed to load HuggingFace model: {str(e)}")
            raise

    async def unload_model(self) -> None:
        if self._model is not None:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._model = None
            self._tokenizer = None
            logger.info("HuggingFace model unloaded")

    async def inference(self, input_text: str) -> str:
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Model or tokenizer not loaded")
            
        start_time = time.time()
        try:
            inputs = self._tokenizer(input_text, return_tensors="pt")
            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}
                
            with torch.no_grad():
                outputs = self._model(**inputs)
                
            self.update_metrics(start_time, True)
            return self._tokenizer.decode(outputs.logits.argmax(dim=-1)[0])
        except Exception as e:
            self.update_metrics(start_time, False, str(e))
            raise

class GoogleADKAdapter(BaseModelAdapter):
    """Adapter for Google AI Development Kit models"""

    async def load_model(self) -> None:
        try:
            # Initialize ADK client
            aiplatform.init(project=self.config.model_config.get("project_id"))
            
            # Get model endpoint
            self._model = aiplatform.Model(
                model_name=self.config.model_path,
                project=self.config.model_config.get("project_id"),
                location=self.config.model_config.get("location", "us-central1")
            )
            
            logger.info(f"Successfully initialized Google ADK model {self.config.model_path}")
        except Exception as e:
            logger.error(f"Failed to initialize Google ADK model: {str(e)}")
            raise

    async def unload_model(self) -> None:
        self._model = None
        logger.info("Google ADK model reference cleared")

    async def inference(self, input_text: str) -> str:
        if self._model is None:
            raise RuntimeError("Model not initialized")
            
        start_time = time.time()
        try:
            # Create prediction request
            instances = [{"text": input_text}]
            prediction = await self._model.predict_async(instances=instances)
            
            self.update_metrics(start_time, True)
            return prediction.predictions[0]
        except Exception as e:
            self.update_metrics(start_time, False, str(e))
            raise

class ModelManager:
    """
    Manages model lifecycle and provides interface for model switching
    """
    
    def __init__(self):
        self._current_adapter: Optional[BaseModelAdapter] = None
        self._config: Optional[ModelConfig] = None

    async def load_model(self, config: ModelConfig) -> None:
        """Load a new model based on configuration"""
        # Unload current model if exists
        if self._current_adapter is not None:
            await self.unload_model()

        # Create appropriate adapter
        adapter_map = {
            "pytorch": PyTorchAdapter,
            "huggingface": HuggingFaceAdapter,
            "adk": GoogleADKAdapter
        }
        
        adapter_class = adapter_map.get(config.model_type.lower())
        if adapter_class is None:
            raise ValueError(f"Unsupported model type: {config.model_type}")

        # Initialize and load new model
        self._current_adapter = adapter_class(config)
        await self._current_adapter.load_model()
        self._config = config

    async def unload_model(self) -> None:
        """Unload current model"""
        if self._current_adapter is not None:
            await self._current_adapter.unload_model()
            self._current_adapter = None
            self._config = None

    async def switch_model(self, new_config: ModelConfig) -> None:
        """Switch to a different model"""
        await self.load_model(new_config)
        logger.info(f"Successfully switched to model: {new_config.model_path}")

    async def inference(self, input_text: str) -> str:
        """Run inference using current model"""
        if self._current_adapter is None:
            raise RuntimeError("No model loaded")
        return await self._current_adapter.inference(input_text)

    @property
    def current_metrics(self) -> Optional[ModelMetrics]:
        """Get current model performance metrics"""
        return self._current_adapter.metrics if self._current_adapter else None

    @property
    def current_config(self) -> Optional[ModelConfig]:
        """Get current model configuration"""
        return self._config
