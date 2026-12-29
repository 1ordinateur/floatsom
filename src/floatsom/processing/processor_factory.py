"""
ProcessorFactory - Factory pattern for creating appropriate processors
Eliminates circular dependencies and provides clean instantiation
"""

from typing import Optional, Tuple
import logging

from .._optional_dependencies import require_ray
from .base_processor import ProcessingMethod
from ..floatsom_params import RayConfig, ProcessingConfig
from .processing_params import BatchConfig, ChunkingConfig

logger = logging.getLogger(__name__)


class ProcessorFactory:
    """
    Factory for creating processing method instances based on configuration.
    Follows SOLID principles by depending on abstractions (ProcessingMethod).
    """

    @staticmethod
    def _assert_local_gpu_available(config: ProcessingConfig) -> None:
        """Ensure a local GPU is available for FloatSOM runtime processing."""

        try:
            import cupy as cp  # type: ignore
        except Exception as exc:  # pragma: no cover - best effort import guard
            raise RuntimeError(
                "GPU processing requested but CuPy is not available. "
                "Install CuPy."
            ) from exc

        try:
            gpu_count = cp.cuda.runtime.getDeviceCount()
        except Exception as exc:  # pragma: no cover - CUDA runtime errors vary by platform
            raise RuntimeError(
                "GPU processing requested but CUDA devices could not be detected."
            ) from exc

        if gpu_count <= 0:
            raise RuntimeError(
                "GPU processing requested but no CUDA devices were detected."
            )
    
    @staticmethod
    def create(processing_config: ProcessingConfig,
               n_features: Optional[int] = None,
               n_nodes: Optional[int] = None) -> ProcessingMethod:
        """
        Create appropriate processor based on configuration.
        
        Args:
            processing_config: ProcessingConfig with method and parameters
            n_features: Optional number of features for chunk size calculation
            n_nodes: Optional number of SOM nodes for chunk size calculation
            
        Returns:
            ProcessingMethod implementation (BatchProcessor or RayBatchProcessor)
            
        Raises:
            ValueError: If processing method is not supported
        """
        method = processing_config.method
        
        if method == "batch":
            return ProcessorFactory._create_batch_processor(processing_config, n_features, n_nodes)
        else:
            raise ValueError(f"Unknown processing method: {method}")
    
    @staticmethod
    def _create_batch_processor(config: ProcessingConfig,
                               n_features: Optional[int] = None,
                               n_nodes: Optional[int] = None) -> ProcessingMethod:
        """
        Create batch processor - either single-GPU or multi-GPU Ray version.
        
        Args:
            config: ProcessingConfig with batch parameters and optional ray_config
            n_features: Optional number of features for chunk size calculation
            n_nodes: Optional number of SOM nodes for chunk size calculation
            
        Returns:
            BatchProcessor or RayBatchProcessor instance
        """
        # Chunk size must be explicitly provided
        chunk_size = config.chunk_size
        if chunk_size is None:
            raise ValueError("chunk_size must be explicitly provided in ProcessingConfig")
        
        # Create BatchConfig with guaranteed chunk_size
        batch_config = BatchConfig(
            batch_mode=config.batch_mode,
            chunk_size=chunk_size,  # Always set
            weight_update_frequency=getattr(config, 'weight_update_frequency', 10)
        )
        
        # Check if Ray multi-GPU is requested
        if config.ray_config is not None:
            require_ray()
            from .ray_ops.ray_batch_processor import RayBatchProcessor
            logger.info("Creating RayBatchProcessor for multi-GPU training")
            return RayBatchProcessor(batch_config, config.ray_config, config)
        
        # Create standard single-GPU processor
        ProcessorFactory._assert_local_gpu_available(config)
        from .batch_processor import BatchProcessor
        logger.info("Creating BatchProcessor for single-GPU training")
        return BatchProcessor(batch_config)
    
    @staticmethod
    def create_from_params(params) -> ProcessingMethod:
        """
        Convenience method to create processor from FloatSOMParams.
        
        Args:
            params: FloatSOMParams instance
            
        Returns:
            ProcessingMethod implementation
        """
        if not hasattr(params, 'processing_config'):
            raise ValueError("params must have processing_config attribute")
        
        return ProcessorFactory.create(params.processing_config)
