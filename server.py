#!/usr/bin/env python3
"""
Qwen3 Embedding Server using MLX on Apple Silicon

A high-performance text embedding server optimized for Apple Silicon Macs,
providing REST API access to Qwen3 embedding models via the MLX framework.
"""

import os
import sys
import time
import asyncio
import logging
import gc
import base64
import struct
from typing import List, Optional, Dict, Any, Tuple, Union
from functools import lru_cache
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum

import numpy as np
import mlx
import mlx.core as mx
from mlx_lm import load
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict, field_validator
import uvicorn
import sqlite3
import threading
from collections import deque, defaultdict
from datetime import datetime, timedelta

# Constants
DEFAULT_MODEL = "mlx-community/Qwen3-Embedding-8B-4bit-DWQ"

# Available models configuration
AVAILABLE_MODELS = {
    "mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ": {
        "alias": ["small", "0.6b", "default", "qwen3-embedding-0.6b"],
        "embedding_dim": 1024,
        "description": "Small 0.6B parameter model, fast and efficient"
    },
    "mlx-community/Qwen3-Embedding-4B-4bit-DWQ": {
        "alias": ["medium", "4b", "qwen3-embedding-4b"],
        "embedding_dim": 2560,
        "description": "Medium 4B parameter model, balanced performance"
    },
    "mlx-community/Qwen3-Embedding-8B-4bit-DWQ": {
        "alias": ["large", "8b", "qwen3-embedding-8b"],
        "embedding_dim": 4096,
        "description": "Large 8B parameter model, higher quality embeddings"
    }
}

# Build alias mapping
MODEL_ALIASES = {}
for model_name, config in AVAILABLE_MODELS.items():
    for alias in config.get("alias", []):
        MODEL_ALIASES[alias.lower()] = model_name
MIN_BATCH_SIZE = 1
DEFAULT_MAX_BATCH = 32  # Limited to prevent MLX buffer cache bloat
DEFAULT_MAX_LENGTH = 8192
DEFAULT_PORT = 8000
DEFAULT_HOST = "0.0.0.0"
DEFAULT_MAX_CONCURRENT_REQUESTS = 4  # Limit concurrent request processing (reduced due to MLX buffer cache)

# Configure logging
def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure application logging"""
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=log_format,
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

# Initialize logger
logger = setup_logging(os.getenv("LOG_LEVEL", "INFO"))

# Utility functions
def encode_embedding_base64(embedding: List[float]) -> str:
    """
    Encode a float embedding array as a base64 string.

    Args:
        embedding: List of floats representing the embedding

    Returns:
        Base64-encoded string
    """
    # Pack floats as little-endian IEEE 754 floats
    float_bytes = struct.pack(f'<{len(embedding)}f', *embedding)
    # Encode to base64
    return base64.b64encode(float_bytes).decode('utf-8')

# Configuration
@dataclass
class ServerConfig:
    """Server configuration"""
    model_name: str = os.getenv("MODEL_NAME", DEFAULT_MODEL)
    max_batch_size: int = int(os.getenv("MAX_BATCH_SIZE", str(DEFAULT_MAX_BATCH)))
    max_text_length: int = int(os.getenv("MAX_TEXT_LENGTH", str(DEFAULT_MAX_LENGTH)))
    port: int = int(os.getenv("PORT", str(DEFAULT_PORT)))
    host: str = os.getenv("HOST", DEFAULT_HOST)
    enable_cors: bool = os.getenv("ENABLE_CORS", "true").lower() == "true"
    max_concurrent_requests: int = int(os.getenv("MAX_CONCURRENT_REQUESTS", str(DEFAULT_MAX_CONCURRENT_REQUESTS)))
    cors_origins: List[str] = None

    # Metrics configuration
    metrics_db_path: str = os.getenv("METRICS_DB_PATH", "./metrics.db")
    metrics_retention_days: int = int(os.getenv("METRICS_RETENTION_DAYS", "30"))
    metrics_bucket_size_seconds: int = int(os.getenv("METRICS_BUCKET_SIZE_SECONDS", "60"))

    def __post_init__(self):
        """Validate configuration"""
        if self.cors_origins is None:
            self.cors_origins = os.getenv("CORS_ORIGINS", "*").split(",")
        if self.max_batch_size < MIN_BATCH_SIZE:
            raise ValueError(f"max_batch_size must be at least {MIN_BATCH_SIZE}")
        if self.max_text_length < 1:
            raise ValueError("max_text_length must be positive")
        if self.port < 1 or self.port > 65535:
            raise ValueError("port must be between 1 and 65535")
        if self.max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be at least 1")
        if self.metrics_retention_days < 1:
            raise ValueError("metrics_retention_days must be at least 1")
        if self.metrics_bucket_size_seconds < 1:
            raise ValueError("metrics_bucket_size_seconds must be at least 1")

# Load configuration
config = ServerConfig()

class ModelStatus(str, Enum):
    """Model status enumeration"""
    LOADING = "loading"
    READY = "ready"
    ERROR = "error"
    UNLOADED = "unloaded"

class ModelManager:
    """
    Manages MLX model loading, caching, and inference.
    
    This class handles the lifecycle of multiple embedding models,
    including loading, warming up, and generating embeddings.
    """
    
    def __init__(self, config: ServerConfig):
        self.config = config
        self.models: Dict[str, Tuple[Any, Any]] = {}  # model_name -> (model, tokenizer)
        self.model_status: Dict[str, ModelStatus] = {}  # model_name -> status
        self.model_load_times: Dict[str, float] = {}  # model_name -> load_time
        self._locks: Dict[str, asyncio.Lock] = {}  # model_name -> lock
        self._embedding_cache: Dict[str, np.ndarray] = {}
        self._global_lock = asyncio.Lock()  # For managing model dict
        self.max_loaded_models = 2  # Maximum models to keep in memory
        self._request_semaphore = asyncio.Semaphore(config.max_concurrent_requests)  # Limit concurrent requests
        
    def _resolve_model_name(self, model_identifier: Optional[str] = None) -> str:
        """Resolve model identifier to actual model name"""
        if not model_identifier:
            return self.config.model_name
        
        # Check if it's an alias
        model_lower = model_identifier.lower()
        if model_lower in MODEL_ALIASES:
            return MODEL_ALIASES[model_lower]
        
        # Check if it's a valid model name
        if model_identifier in AVAILABLE_MODELS:
            return model_identifier
        
        # Invalid model
        raise ValueError(f"Unknown model: {model_identifier}. Available: {list(AVAILABLE_MODELS.keys())}")
    
    async def load_model(self, model_name: Optional[str] = None) -> str:
        """Load and initialize the specified embedding model
        
        Args:
            model_name: Model name or alias. If None, uses default.
            
        Returns:
            The resolved model name
        """
        model_name = self._resolve_model_name(model_name)
        
        # Check if already loaded
        if model_name in self.models and self.model_status.get(model_name) == ModelStatus.READY:
            return model_name
        
        # Get or create lock for this model
        async with self._global_lock:
            if model_name not in self._locks:
                self._locks[model_name] = asyncio.Lock()
        
        async with self._locks[model_name]:
            # Double-check after acquiring lock
            if model_name in self.models and self.model_status.get(model_name) == ModelStatus.READY:
                return model_name
            
            self.model_status[model_name] = ModelStatus.LOADING
            logger.info(f"Loading model: {model_name}")
            start_time = time.time()
            
            try:
                # Check if we need to evict a model
                await self._manage_memory(model_name)
                
                # Load model and tokenizer
                model, tokenizer = load(model_name)
                
                # Validate model architecture
                if not hasattr(model, 'model'):
                    raise ValueError("Invalid model architecture: missing 'model' attribute")
                
                # Store the model
                self.models[model_name] = (model, tokenizer)
                
                # Warm up the model
                logger.info(f"Warming up model {model_name}...")
                await self._warmup(model_name)
                
                self.model_load_times[model_name] = time.time() - start_time
                self.model_status[model_name] = ModelStatus.READY
                logger.info(f"Model {model_name} loaded successfully in {self.model_load_times[model_name]:.2f}s")
                
                return model_name
                
            except Exception as e:
                self.model_status[model_name] = ModelStatus.ERROR
                logger.error(f"Failed to load model {model_name}: {e}", exc_info=True)
                raise RuntimeError(f"Model loading failed: {e}") from e
    
    async def _manage_memory(self, new_model: str) -> None:
        """Manage memory by evicting models if necessary"""
        if len(self.models) >= self.max_loaded_models:
            # Find least recently used model (simple strategy)
            # In production, you'd want proper LRU tracking
            models_to_evict = [m for m in self.models.keys() if m != new_model]
            if models_to_evict:
                evict_model = models_to_evict[0]  # Simple: evict first
                logger.info(f"Evicting model {evict_model} to make room for {new_model}")
                del self.models[evict_model]
                self.model_status[evict_model] = ModelStatus.UNLOADED
                # Clear cache entries for this model
                cache_keys_to_remove = [k for k in self._embedding_cache.keys() if k.startswith(f"{evict_model}:")]
                for key in cache_keys_to_remove:
                    del self._embedding_cache[key]
    
    async def _warmup(self, model_name: str) -> None:
        """Warm up model to compile Metal kernels"""
        try:
            # Don't call generate_embeddings as it will call load_model again
            # Instead, directly process test data
            test_texts = ["warmup", "test"]
            model, tokenizer = self.models[model_name]
            
            for text in test_texts:
                tokens = tokenizer.encode(text)
                if len(tokens) > self.config.max_text_length:
                    tokens = tokens[:self.config.max_text_length]
                
                input_ids = mx.array([tokens])
                hidden_states = self._get_hidden_states(input_ids, model)
                pooled = mx.mean(hidden_states, axis=1)
                mx.eval(pooled)  # Force evaluation to compile kernels
                
        except Exception as e:
            logger.warning(f"Warmup failed for {model_name} (non-critical): {e}")
    
    def _get_hidden_states(self, input_ids: mx.array, model: Any) -> mx.array:
        """
        Extract hidden states from the model before output projection.

        Args:
            input_ids: Token IDs as MLX array [batch_size, seq_len]

        Returns:
            Hidden states [batch_size, seq_len, hidden_dim]
        """
        # Get token embeddings
        h = model.model.embed_tokens(input_ids)

        # Pass through transformer layers
        for layer in model.model.layers:
            h = layer(h, mask=None, cache=None)

        # Apply final layer normalization
        h = model.model.norm(h)

        return h
    
    async def generate_embeddings(
        self, 
        texts: List[str], 
        model_name: Optional[str] = None,
        normalize: bool = True
    ) -> Tuple[np.ndarray, str, int]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of input texts
            model_name: Model to use (name or alias)
            normalize: Whether to L2-normalize embeddings
            
        Returns:
            Tuple of (embeddings, model_name, embedding_dim)
        """
        # Resolve and load model if needed
        model_name = await self.load_model(model_name)

        if self.model_status.get(model_name) != ModelStatus.READY:
            raise RuntimeError(f"Model {model_name} not ready (status: {self.model_status.get(model_name)})")

        if not texts:
            embedding_dim = AVAILABLE_MODELS[model_name]["embedding_dim"]
            return np.array([]), model_name, embedding_dim

        # Use semaphore to limit concurrent request processing
        async with self._request_semaphore:
            model, tokenizer = self.models[model_name]
            embedding_dim = AVAILABLE_MODELS[model_name]["embedding_dim"]

            embeddings = []

            for idx, text in enumerate(texts):
                # Cache disabled to prevent memory buildup
                # cache_key = f"{model_name}:{text}:{normalize}"
                # if cache_key in self._embedding_cache:
                #     embeddings.append(self._embedding_cache[cache_key])
                #     continue

                # Tokenize text
                tokens = tokenizer.encode(text)

                # Truncate if necessary
                if len(tokens) > self.config.max_text_length:
                    logger.warning(f"Truncating text from {len(tokens)} to {self.config.max_text_length} tokens")
                    tokens = tokens[:self.config.max_text_length]

                # Convert to MLX array with batch dimension
                input_ids = mx.array([tokens])

                # Get hidden states
                hidden_states = self._get_hidden_states(input_ids, model)

                # Mean pooling across sequence dimension
                pooled = mx.mean(hidden_states, axis=1)  # [1, hidden_dim]

                # Normalize if requested
                if normalize:
                    norm = mx.linalg.norm(pooled, axis=1, keepdims=True)
                    pooled = pooled / mx.maximum(norm, 1e-9)
                    del norm  # Free immediately

                # Force evaluation and convert to numpy
                mx.eval(pooled)
                embedding = np.array(pooled.tolist()[0], dtype=np.float32)

                # Explicitly delete MLX arrays to free memory immediately
                del input_ids
                del hidden_states
                del pooled

                # Cache disabled to prevent memory buildup
                # if len(self._embedding_cache) < 100:  # Simple cache size limit
                #     self._embedding_cache[cache_key] = embedding

                embeddings.append(embedding)

                # Periodic garbage collection for large batches to prevent accumulation
                if (idx + 1) % 10 == 0:
                    gc.collect()

            result = np.array(embeddings, dtype=np.float32), model_name, embedding_dim

            # Force garbage collection to help free MLX arrays and numpy data
            # This is especially important under high request load
            gc.collect()

            # Clear MLX cache to release GPU memory
            mx.clear_cache()

            return result
    
    def get_status(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """Get current model status and information"""
        if model_name:
            model_name = self._resolve_model_name(model_name)
            return {
                "status": self.model_status.get(model_name, ModelStatus.UNLOADED).value,
                "model_name": model_name,
                "embedding_dim": AVAILABLE_MODELS[model_name]["embedding_dim"],
                "load_time": self.model_load_times.get(model_name),
                "description": AVAILABLE_MODELS[model_name]["description"]
            }
        
        # Return status for all models
        models_status = {}
        for name in AVAILABLE_MODELS:
            models_status[name] = {
                "status": self.model_status.get(name, ModelStatus.UNLOADED).value,
                "embedding_dim": AVAILABLE_MODELS[name]["embedding_dim"],
                "load_time": self.model_load_times.get(name),
                "aliases": AVAILABLE_MODELS[name]["alias"],
                "description": AVAILABLE_MODELS[name]["description"]
            }
        
        return {
            "loaded_models": list(self.models.keys()),
            "default_model": self.config.model_name,
            "max_batch_size": self.config.max_batch_size,
            "max_text_length": self.config.max_text_length,
            "cache_size": len(self._embedding_cache),
            "models": models_status
        }


class MetricsTracker:
    """
    Comprehensive metrics tracking with SQLite persistence.

    Tracks requests, tokens, latency, errors, and batch sizes with 30-day retention.
    Provides real-time statistics and historical data analysis.
    """

    def __init__(self, config: ServerConfig):
        self.config = config
        self.db_path = config.metrics_db_path
        self.retention_days = config.metrics_retention_days
        self.bucket_size = config.metrics_bucket_size_seconds

        # In-memory data structures for real-time tracking
        self._lock = threading.Lock()

        # Request tracking
        self.total_requests = 0
        self.total_success = 0
        self.total_errors = 0
        self.request_timestamps = deque(maxlen=10000)  # Keep last 10k requests for rate calc

        # Token tracking
        self.total_tokens = 0
        self.token_history = deque(maxlen=10000)  # (timestamp, token_count)

        # Per-model tracking
        self.model_requests = defaultdict(int)
        self.model_tokens = defaultdict(int)
        self.model_request_timestamps = defaultdict(lambda: deque(maxlen=1000))
        self.model_token_history = defaultdict(lambda: deque(maxlen=1000))

        # Latency tracking (milliseconds)
        self.latency_samples = deque(maxlen=10000)  # Keep recent samples for percentile calc

        # Error tracking
        self.errors_by_type = defaultdict(int)

        # Batch size tracking
        self.batch_sizes = deque(maxlen=10000)

        # Database setup
        self._init_database()

        # Background task for periodic DB writes
        self._last_db_write = time.time()
        self._write_interval = 60  # Write to DB every 60 seconds

        logger.info(f"MetricsTracker initialized with {self.retention_days}-day retention")

    def _init_database(self):
        """Initialize SQLite database and create tables"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Create metrics table with time bucketing
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS metrics_buckets (
                    bucket_time INTEGER PRIMARY KEY,
                    model_name TEXT,
                    requests INTEGER DEFAULT 0,
                    tokens INTEGER DEFAULT 0,
                    errors INTEGER DEFAULT 0,
                    latency_p50 REAL,
                    latency_p95 REAL,
                    latency_p99 REAL,
                    avg_batch_size REAL
                )
            ''')

            # Create index for faster queries
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_bucket_time
                ON metrics_buckets(bucket_time DESC)
            ''')

            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_model_time
                ON metrics_buckets(model_name, bucket_time DESC)
            ''')

            # Create error log table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS error_log (
                    timestamp INTEGER,
                    error_type TEXT,
                    error_message TEXT,
                    model_name TEXT
                )
            ''')

            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_error_timestamp
                ON error_log(timestamp DESC)
            ''')

            conn.commit()
            conn.close()

            # Clean up old data
            self._cleanup_old_data()

        except Exception as e:
            logger.error(f"Failed to initialize metrics database: {e}")

    def _cleanup_old_data(self):
        """Remove data older than retention period"""
        try:
            cutoff_time = int(time.time()) - (self.retention_days * 86400)

            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            cursor.execute('DELETE FROM metrics_buckets WHERE bucket_time < ?', (cutoff_time,))
            cursor.execute('DELETE FROM error_log WHERE timestamp < ?', (cutoff_time,))

            deleted_metrics = cursor.rowcount
            conn.commit()
            conn.close()

            if deleted_metrics > 0:
                logger.info(f"Cleaned up {deleted_metrics} old metrics records")

        except Exception as e:
            logger.error(f"Failed to cleanup old metrics: {e}")

    def record_request(self, model_name: str, success: bool = True, error_type: Optional[str] = None):
        """Record a request with model and success status"""
        with self._lock:
            timestamp = time.time()

            self.total_requests += 1
            if success:
                self.total_success += 1
            else:
                self.total_errors += 1
                if error_type:
                    self.errors_by_type[error_type] += 1

            self.request_timestamps.append(timestamp)
            self.model_requests[model_name] += 1
            self.model_request_timestamps[model_name].append(timestamp)

            # Check if we need to write to DB
            if timestamp - self._last_db_write > self._write_interval:
                self._flush_to_database()

    def record_tokens(self, model_name: str, token_count: int):
        """Record token usage for a request"""
        with self._lock:
            timestamp = time.time()

            self.total_tokens += token_count
            self.token_history.append((timestamp, token_count))

            self.model_tokens[model_name] += token_count
            self.model_token_history[model_name].append((timestamp, token_count))

    def record_latency(self, latency_ms: float):
        """Record request latency in milliseconds"""
        with self._lock:
            self.latency_samples.append(latency_ms)

    def record_batch_size(self, batch_size: int):
        """Record batch size"""
        with self._lock:
            self.batch_sizes.append(batch_size)

    def record_error(self, error_type: str, error_message: str, model_name: Optional[str] = None):
        """Record an error with details"""
        with self._lock:
            timestamp = int(time.time())

            try:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                cursor.execute(
                    'INSERT INTO error_log (timestamp, error_type, error_message, model_name) VALUES (?, ?, ?, ?)',
                    (timestamp, error_type, error_message, model_name)
                )
                conn.commit()
                conn.close()
            except Exception as e:
                logger.error(f"Failed to record error to database: {e}")

    def _calculate_percentile(self, data: list, percentile: float) -> Optional[float]:
        """Calculate percentile from a list of values"""
        if not data:
            return None

        sorted_data = sorted(data)
        index = int(len(sorted_data) * percentile)
        index = min(index, len(sorted_data) - 1)
        return sorted_data[index]

    def _calculate_rate(self, timestamps: deque, window_seconds: float) -> float:
        """Calculate rate (items per minute) from timestamps within a time window"""
        if not timestamps:
            return 0.0

        current_time = time.time()
        cutoff_time = current_time - window_seconds

        # Count timestamps within window
        count = sum(1 for ts in timestamps if ts >= cutoff_time)

        # Convert to per-minute rate
        rate_per_second = count / window_seconds
        rate_per_minute = rate_per_second * 60

        return rate_per_minute

    def _calculate_token_rate(self, token_history: deque, window_seconds: float) -> float:
        """Calculate tokens per second from token history within a time window"""
        if not token_history:
            return 0.0

        current_time = time.time()
        cutoff_time = current_time - window_seconds

        # Sum tokens within window
        total_tokens = sum(tokens for ts, tokens in token_history if ts >= cutoff_time)

        # Calculate rate
        return total_tokens / window_seconds if window_seconds > 0 else 0.0

    def _flush_to_database(self):
        """Flush current metrics to database"""
        try:
            current_bucket = int(time.time() / self.bucket_size) * self.bucket_size

            # Calculate current percentiles
            p50 = self._calculate_percentile(list(self.latency_samples), 0.50)
            p95 = self._calculate_percentile(list(self.latency_samples), 0.95)
            p99 = self._calculate_percentile(list(self.latency_samples), 0.99)
            avg_batch = sum(self.batch_sizes) / len(self.batch_sizes) if self.batch_sizes else 0

            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Write overall metrics
            cursor.execute('''
                INSERT OR REPLACE INTO metrics_buckets
                (bucket_time, model_name, requests, tokens, errors, latency_p50, latency_p95, latency_p99, avg_batch_size)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (current_bucket, '__overall__', self.total_success, self.total_tokens, self.total_errors, p50, p95, p99, avg_batch))

            # Write per-model metrics
            for model_name in self.model_requests.keys():
                cursor.execute('''
                    INSERT OR REPLACE INTO metrics_buckets
                    (bucket_time, model_name, requests, tokens, errors, latency_p50, latency_p95, latency_p99, avg_batch_size)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    current_bucket,
                    model_name,
                    self.model_requests[model_name],
                    self.model_tokens.get(model_name, 0),
                    0,  # Per-model errors not currently tracked
                    p50,
                    p95,
                    p99,
                    avg_batch
                ))

            conn.commit()
            conn.close()

            self._last_db_write = time.time()

        except Exception as e:
            logger.error(f"Failed to flush metrics to database: {e}")

    def get_stats(self) -> Dict[str, Any]:
        """Get comprehensive statistics"""
        with self._lock:
            # Calculate rates for different time windows
            rpm_1min = self._calculate_rate(self.request_timestamps, 60)
            rpm_5min = self._calculate_rate(self.request_timestamps, 300)
            rpm_15min = self._calculate_rate(self.request_timestamps, 900)

            tps_1min = self._calculate_token_rate(self.token_history, 60)
            tps_5min = self._calculate_token_rate(self.token_history, 300)
            tps_15min = self._calculate_token_rate(self.token_history, 900)

            # Calculate percentiles
            p50 = self._calculate_percentile(list(self.latency_samples), 0.50)
            p95 = self._calculate_percentile(list(self.latency_samples), 0.95)
            p99 = self._calculate_percentile(list(self.latency_samples), 0.99)

            # Batch size statistics
            batch_p50 = self._calculate_percentile(list(self.batch_sizes), 0.50)
            batch_p95 = self._calculate_percentile(list(self.batch_sizes), 0.95)
            batch_avg = sum(self.batch_sizes) / len(self.batch_sizes) if self.batch_sizes else 0

            # Per-model stats
            per_model = {}
            for model_name in self.model_requests.keys():
                model_rpm = self._calculate_rate(self.model_request_timestamps[model_name], 60)
                model_tps = self._calculate_token_rate(self.model_token_history[model_name], 60)

                per_model[model_name] = {
                    "requests_per_minute": round(model_rpm, 2),
                    "tokens_per_second": round(model_tps, 2),
                    "total_requests": self.model_requests[model_name],
                    "total_tokens": self.model_tokens.get(model_name, 0)
                }

            # Calculate error rate
            error_rate = (self.total_errors / self.total_requests * 100) if self.total_requests > 0 else 0.0

            return {
                "overall": {
                    "requests_per_minute": {
                        "1min": round(rpm_1min, 2),
                        "5min": round(rpm_5min, 2),
                        "15min": round(rpm_15min, 2)
                    },
                    "tokens_per_second": {
                        "1min": round(tps_1min, 2),
                        "5min": round(tps_5min, 2),
                        "15min": round(tps_15min, 2)
                    },
                    "total_requests": self.total_requests,
                    "total_success": self.total_success,
                    "total_errors": self.total_errors,
                    "total_tokens": self.total_tokens,
                    "error_rate_percent": round(error_rate, 2)
                },
                "per_model": per_model,
                "latency_ms": {
                    "p50": round(p50, 2) if p50 is not None else None,
                    "p95": round(p95, 2) if p95 is not None else None,
                    "p99": round(p99, 2) if p99 is not None else None,
                    "samples": len(self.latency_samples)
                },
                "batch_sizes": {
                    "avg": round(batch_avg, 2),
                    "p50": batch_p50,
                    "p95": batch_p95,
                    "samples": len(self.batch_sizes)
                },
                "errors_by_type": dict(self.errors_by_type)
            }

    def get_historical_stats(self, hours: int = 24) -> Dict[str, Any]:
        """Get historical statistics from database"""
        try:
            cutoff_time = int(time.time()) - (hours * 3600)

            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Get overall historical stats
            cursor.execute('''
                SELECT
                    SUM(requests) as total_requests,
                    SUM(tokens) as total_tokens,
                    SUM(errors) as total_errors,
                    AVG(latency_p50) as avg_p50,
                    AVG(latency_p95) as avg_p95,
                    AVG(latency_p99) as avg_p99
                FROM metrics_buckets
                WHERE bucket_time >= ? AND model_name = '__overall__'
            ''', (cutoff_time,))

            overall_row = cursor.fetchone()

            # Get per-model historical stats
            cursor.execute('''
                SELECT
                    model_name,
                    SUM(requests) as total_requests,
                    SUM(tokens) as total_tokens
                FROM metrics_buckets
                WHERE bucket_time >= ? AND model_name != '__overall__'
                GROUP BY model_name
            ''', (cutoff_time,))

            per_model_rows = cursor.fetchall()

            conn.close()

            # Format results
            per_model = {}
            for row in per_model_rows:
                model_name, requests, tokens = row
                per_model[model_name] = {
                    "requests": requests or 0,
                    "tokens": tokens or 0
                }

            return {
                "time_window_hours": hours,
                "overall": {
                    "requests": overall_row[0] or 0,
                    "tokens": overall_row[1] or 0,
                    "errors": overall_row[2] or 0,
                    "avg_latency_p50_ms": round(overall_row[3], 2) if overall_row[3] else None,
                    "avg_latency_p95_ms": round(overall_row[4], 2) if overall_row[4] else None,
                    "avg_latency_p99_ms": round(overall_row[5], 2) if overall_row[5] else None
                },
                "per_model": per_model
            }

        except Exception as e:
            logger.error(f"Failed to get historical stats: {e}")
            return {"error": str(e)}


# Initialize model manager
model_manager = ModelManager(config)

# Initialize metrics tracker
metrics_tracker = MetricsTracker(config)

# Pydantic models with validation
class EmbedRequest(BaseModel):
    """Single text embedding request"""
    model_config = ConfigDict(str_strip_whitespace=True)
    
    text: str = Field(
        ..., 
        description="Text to embed",
        min_length=1,
        max_length=config.max_text_length * 10  # Approximate char limit
    )
    model: Optional[str] = Field(
        default=None,
        description="Model to use (name or alias like 'small', 'large'). Defaults to configured model."
    )
    normalize: bool = Field(
        default=True, 
        description="Apply L2 normalization to embeddings"
    )
    
    @field_validator('text')
    def validate_text(cls, v):
        if not v or v.isspace():
            raise ValueError("Text cannot be empty or whitespace only")
        return v

class EmbedResponse(BaseModel):
    """Single embedding response"""
    embedding: List[float] = Field(..., description="Embedding vector")
    model: str = Field(..., description="Model name used")
    dim: int = Field(..., description="Embedding dimension")
    normalized: bool = Field(..., description="Whether embedding is normalized")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")

class BatchEmbedRequest(BaseModel):
    """Batch embedding request"""
    model_config = ConfigDict(str_strip_whitespace=True)
    
    texts: List[str] = Field(
        ...,
        description="List of texts to embed",
        min_length=1,
        max_length=config.max_batch_size  # Limited to prevent MLX buffer cache bloat
    )
    model: Optional[str] = Field(
        default=None,
        description="Model to use (name or alias like 'small', 'large'). Defaults to configured model."
    )
    normalize: bool = Field(
        default=True,
        description="Apply L2 normalization to embeddings"
    )
    
    @field_validator('texts')
    def validate_texts(cls, v):
        if not v:
            raise ValueError("Text list cannot be empty")
        for i, text in enumerate(v):
            if not text or text.isspace():
                raise ValueError(f"Text at index {i} cannot be empty or whitespace only")
        return v

class BatchEmbedResponse(BaseModel):
    """Batch embedding response"""
    embeddings: List[List[float]] = Field(..., description="List of embedding vectors")
    model: str = Field(..., description="Model name used")
    dim: int = Field(..., description="Embedding dimension")
    count: int = Field(..., description="Number of embeddings")
    normalized: bool = Field(..., description="Whether embeddings are normalized")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")

class HealthResponse(BaseModel):
    """Health check response"""
    status: str = Field(..., description="Service health status")
    model_status: str = Field(..., description="Model status")
    model_name: str = Field(..., description="Model name")
    embedding_dim: int = Field(..., description="Embedding dimension")
    memory_usage_mb: Optional[float] = Field(None, description="Memory usage in MB")
    uptime_seconds: float = Field(..., description="Service uptime in seconds")

# OpenAI-compatible API models
class OpenAIEmbeddingRequest(BaseModel):
    """OpenAI-compatible embedding request"""
    model_config = ConfigDict(str_strip_whitespace=True)

    input: Union[str, List[str]] = Field(
        ...,
        description="Input text or array of texts to embed"
    )
    model: str = Field(
        ...,
        description="Model to use (use native aliases: 'small', 'medium', 'large' or full model names)"
    )
    encoding_format: Optional[str] = Field(
        default="float",
        description="Encoding format for embeddings: 'float' or 'base64'"
    )
    dimensions: Optional[int] = Field(
        default=None,
        description="Number of dimensions (ignored, always returns full embeddings)"
    )
    user: Optional[str] = Field(
        default=None,
        description="Optional user identifier for tracking"
    )

    @field_validator('input')
    def validate_input(cls, v):
        if isinstance(v, str):
            if not v or v.isspace():
                raise ValueError("Input text cannot be empty or whitespace only")
        elif isinstance(v, list):
            if not v:
                raise ValueError("Input list cannot be empty")
            for i, text in enumerate(v):
                if not text or text.isspace():
                    raise ValueError(f"Text at index {i} cannot be empty or whitespace only")
        else:
            raise ValueError("Input must be a string or list of strings")
        return v

    @field_validator('encoding_format')
    def validate_encoding_format(cls, v):
        if v and v not in ["float", "base64"]:
            raise ValueError("encoding_format must be 'float' or 'base64'")
        return v

class UsageInfo(BaseModel):
    """Token usage information"""
    prompt_tokens: int = Field(..., description="Number of tokens in the prompt")
    total_tokens: int = Field(..., description="Total number of tokens")

class EmbeddingObject(BaseModel):
    """Individual embedding object"""
    object: str = Field(default="embedding", description="Object type")
    embedding: Union[List[float], str] = Field(..., description="Embedding vector or base64-encoded string")
    index: int = Field(..., description="Index in the input array")

class OpenAIEmbeddingResponse(BaseModel):
    """OpenAI-compatible embedding response"""
    object: str = Field(default="list", description="Object type")
    data: List[EmbeddingObject] = Field(..., description="List of embeddings")
    model: str = Field(..., description="Model used")
    usage: UsageInfo = Field(..., description="Token usage information")

# Application lifespan management
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle"""
    # Startup
    logger.info(f"Starting Qwen3 Embedding Server v{app.version}")
    logger.info(f"Configuration: {config}")
    logger.info(f"Available models: {list(AVAILABLE_MODELS.keys())}")

    # Set MLX cache limit to prevent unbounded GPU memory growth
    # 16GB limit - larger cache for better performance while still preventing runaway growth
    cache_limit_bytes = 16 * 1024 * 1024 * 1024  # 16 GB
    mx.set_cache_limit(cache_limit_bytes)
    logger.info(f"MLX cache limit set to {cache_limit_bytes / 1024 / 1024 / 1024:.1f} GB")

    try:
        # Load default model at startup
        await model_manager.load_model(config.model_name)
    except Exception as e:
        logger.error(f"Failed to initialize server with default model: {e}")
        # Server can still start, models will be loaded on demand

    app.state.start_time = time.time()
    
    yield
    
    # Shutdown
    logger.info("Shutting down server...")

# Create FastAPI application
app = FastAPI(
    title="Qwen3 Embedding Server",
    description="High-performance text embedding service using MLX on Apple Silicon",
    version="1.2.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware if enabled
if config.enable_cors:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log HTTP requests with timing and metrics tracking"""
    start_time = time.time()

    # Process request
    try:
        response = await call_next(request)
        process_time = (time.time() - start_time) * 1000

        # Track latency for embedding endpoints
        if request.url.path in ["/embed", "/embed_batch", "/v1/embeddings"]:
            metrics_tracker.record_latency(process_time)

        # Log successful requests
        logger.info(
            f"{request.method} {request.url.path} "
            f"- Status: {response.status_code} "
            f"- Time: {process_time:.2f}ms"
        )

        # Add processing time header
        response.headers["X-Process-Time"] = str(process_time)
        return response

    except Exception as e:
        process_time = (time.time() - start_time) * 1000

        # Track error
        error_type = type(e).__name__
        if request.url.path in ["/embed", "/embed_batch", "/v1/embeddings"]:
            metrics_tracker.record_error(error_type, str(e))

        logger.error(
            f"{request.method} {request.url.path} "
            f"- Error: {e} "
            f"- Time: {process_time:.2f}ms"
        )
        raise

# API Routes
@app.get("/", tags=["General"])
async def root():
    """Get API information"""
    return {
        "service": "Qwen3 Embedding Server",
        "version": app.version,
        "default_model": config.model_name,
        "available_models": list(AVAILABLE_MODELS.keys()),
        "endpoints": {
            "embeddings": "/embed",
            "batch_embeddings": "/embed_batch",
            "openai_embeddings": "/v1/embeddings",
            "health": "/health",
            "metrics": "/metrics",
            "models": "/models",
            "documentation": "/docs"
        }
    }

@app.post(
    "/embed",
    response_model=EmbedResponse,
    tags=["Embeddings"],
    status_code=status.HTTP_200_OK
)
async def embed_single(request: EmbedRequest):
    """
    Generate embedding for a single text.

    This endpoint processes one text at a time and returns
    a normalized embedding vector by default.
    """
    try:
        start_time = time.time()

        # Generate embedding
        embeddings, model_used, embedding_dim = await model_manager.generate_embeddings(
            [request.text],
            model_name=request.model,
            normalize=request.normalize
        )

        # Count tokens for metrics
        _, tokenizer = model_manager.models[model_used]
        tokens = tokenizer.encode(request.text)
        token_count = min(len(tokens), config.max_text_length)

        # Track metrics
        metrics_tracker.record_request(model_used, success=True)
        metrics_tracker.record_tokens(model_used, token_count)
        metrics_tracker.record_batch_size(1)  # Single text

        processing_time = (time.time() - start_time) * 1000

        return EmbedResponse(
            embedding=embeddings[0].tolist(),
            model=model_used,
            dim=embedding_dim,
            normalized=request.normalize,
            processing_time_ms=processing_time
        )

    except Exception as e:
        logger.error(f"Embedding generation failed: {e}", exc_info=True)

        # Track error in metrics
        error_type = type(e).__name__
        model_name = request.model or config.model_name
        metrics_tracker.record_request(model_name, success=False, error_type=error_type)

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Embedding generation failed: {str(e)}"
        )

@app.post(
    "/embed_batch",
    response_model=BatchEmbedResponse,
    tags=["Embeddings"],
    status_code=status.HTTP_200_OK
)
async def embed_batch(request: BatchEmbedRequest):
    """
    Generate embeddings for multiple texts.

    This endpoint efficiently processes multiple texts in batch,
    with automatic chunking for large requests.
    """
    try:
        start_time = time.time()

        # Process all texts
        embeddings, model_used, embedding_dim = await model_manager.generate_embeddings(
            request.texts,
            model_name=request.model,
            normalize=request.normalize
        )

        # Count tokens for metrics
        _, tokenizer = model_manager.models[model_used]
        total_tokens = 0
        for text in request.texts:
            tokens = tokenizer.encode(text)
            token_count = min(len(tokens), config.max_text_length)
            total_tokens += token_count

        # Track metrics
        metrics_tracker.record_request(model_used, success=True)
        metrics_tracker.record_tokens(model_used, total_tokens)
        metrics_tracker.record_batch_size(len(request.texts))

        processing_time = (time.time() - start_time) * 1000

        return BatchEmbedResponse(
            embeddings=embeddings.tolist(),
            model=model_used,
            dim=embedding_dim,
            count=len(embeddings),
            normalized=request.normalize,
            processing_time_ms=processing_time
        )

    except Exception as e:
        logger.error(f"Batch embedding generation failed: {e}", exc_info=True)

        # Track error in metrics
        error_type = type(e).__name__
        model_name = request.model or config.model_name
        metrics_tracker.record_request(model_name, success=False, error_type=error_type)

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch embedding generation failed: {str(e)}"
        )

@app.post(
    "/v1/embeddings",
    response_model=OpenAIEmbeddingResponse,
    tags=["OpenAI Compatible"],
    status_code=status.HTTP_200_OK
)
async def create_embeddings(request: OpenAIEmbeddingRequest):
    """
    OpenAI-compatible embeddings endpoint.

    This endpoint follows the OpenAI API specification for embeddings,
    allowing drop-in compatibility with OpenAI client libraries.

    Note: Use native model names ('small', 'medium', 'large') or full
    model names. The 'dimensions' parameter is ignored - full embeddings
    are always returned.
    """
    try:
        # Normalize input to list of strings
        texts = [request.input] if isinstance(request.input, str) else request.input

        # Validate batch size
        if len(texts) > config.max_batch_size:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Batch size {len(texts)} exceeds maximum of {config.max_batch_size}"
            )

        # Generate embeddings (always normalized for OpenAI compatibility)
        embeddings, model_used, embedding_dim = await model_manager.generate_embeddings(
            texts,
            model_name=request.model,
            normalize=True  # OpenAI always returns normalized embeddings
        )

        # Count tokens for usage tracking
        # Get tokenizer from the loaded model
        _, tokenizer = model_manager.models[model_used]
        total_tokens = 0
        for text in texts:
            tokens = tokenizer.encode(text)
            # Truncate count if text was truncated
            token_count = min(len(tokens), config.max_text_length)
            total_tokens += token_count

        # Track metrics
        metrics_tracker.record_request(model_used, success=True)
        metrics_tracker.record_tokens(model_used, total_tokens)
        metrics_tracker.record_batch_size(len(texts))

        # Format embeddings based on encoding format
        embedding_data = []
        for idx, embedding in enumerate(embeddings):
            embedding_list = embedding.tolist()

            if request.encoding_format == "base64":
                # Encode as base64
                encoded_embedding = encode_embedding_base64(embedding_list)
            else:
                # Return as float array
                encoded_embedding = embedding_list

            embedding_data.append(
                EmbeddingObject(
                    object="embedding",
                    embedding=encoded_embedding,
                    index=idx
                )
            )

        # Create response
        return OpenAIEmbeddingResponse(
            object="list",
            data=embedding_data,
            model=model_used,
            usage=UsageInfo(
                prompt_tokens=total_tokens,
                total_tokens=total_tokens
            )
        )

    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        logger.error(f"OpenAI embeddings generation failed: {e}", exc_info=True)

        # Track error in metrics
        error_type = type(e).__name__
        model_name = request.model or config.model_name
        metrics_tracker.record_request(model_name, success=False, error_type=error_type)

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Embedding generation failed: {str(e)}"
        )

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Monitoring"],
    status_code=status.HTTP_200_OK
)
async def health_check():
    """
    Health check endpoint.
    
    Returns the current health status of the service,
    including model readiness and resource usage.
    """
    try:
        # Get memory usage if available
        memory_mb = None
        try:
            import psutil
            process = psutil.Process()
            memory_mb = process.memory_info().rss / 1024 / 1024
        except ImportError:
            pass
        
        uptime = time.time() - app.state.start_time if hasattr(app.state, 'start_time') else 0
        model_status = model_manager.get_status()
        
        # Check default model status
        default_model_status = model_manager.model_status.get(
            config.model_name, ModelStatus.UNLOADED
        )
        
        return HealthResponse(
            status="healthy" if default_model_status == ModelStatus.READY else "degraded",
            model_status=default_model_status.value,
            model_name=config.model_name,
            embedding_dim=AVAILABLE_MODELS[config.model_name]["embedding_dim"],
            memory_usage_mb=memory_mb,
            uptime_seconds=uptime
        )
        
    except Exception as e:
        logger.error(f"Health check failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Health check failed: {str(e)}"
        )

@app.get("/metrics", tags=["Monitoring"])
async def get_metrics(historical_hours: Optional[int] = None):
    """
    Get detailed metrics and configuration.

    Returns comprehensive information about the service,
    including configuration, model status, and performance metrics.

    Query Parameters:
    - historical_hours: Include historical data for the specified number of hours (optional)
    """
    response = {
        "performance": metrics_tracker.get_stats(),
        "models": model_manager.get_status(),
        "config": {
            "host": config.host,
            "port": config.port,
            "max_batch_size": config.max_batch_size,
            "max_text_length": config.max_text_length,
            "max_concurrent_requests": config.max_concurrent_requests,
            "cors_enabled": config.enable_cors,
            "metrics_retention_days": config.metrics_retention_days
        },
        "version": app.version
    }

    # Add historical data if requested
    if historical_hours is not None and historical_hours > 0:
        response["historical"] = metrics_tracker.get_historical_stats(historical_hours)

    return response

@app.get("/models", tags=["Models"])
async def list_models():
    """
    List available models and their status.
    
    Returns information about all available models,
    their aliases, and current loading status.
    """
    return model_manager.get_status()

# Error handlers
@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    """Handle validation errors"""
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": str(exc)}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected errors"""
    logger.error(f"Unexpected error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An unexpected error occurred"}
    )

# Main entry point
def main():
    """Run the server"""
    uvicorn.run(
        "server:app",
        host=config.host,
        port=config.port,
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
        reload=os.getenv("DEV_MODE", "false").lower() == "true",
        access_log=True
    )

if __name__ == "__main__":
    main()