"""
Base class for LLM-based methods parameter optimization
"""

import os
import json
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Tuple


class BaseLLMMethod(ABC):
    """Base class for all LLM-based methods"""
    
    def __init__(self, method_name: str, config_path: str):
        self.method_name = method_name
        self.config_path = config_path
        
    @abstractmethod
    def get_parameter_description(self) -> str:
        """Get parameter description for this method"""
        pass
    
    @abstractmethod
    def get_default_parameters(self) -> Dict[str, Any]:
        """Get default parameters for this method"""
        pass
    
    @abstractmethod
    def validate_parameters(self, params: Dict[str, Any]) -> bool:
        """Validate parameter values"""
        pass
    
    @abstractmethod
    def apply_parameters(self, params: Dict[str, Any]) -> None:
        """Apply parameters to configuration files"""
        pass
    
    def get_config_file_path(self) -> str:
        """Get the configuration file path for this method"""
        return os.path.join(self.config_path, f"{self.method_name.lower()}_config.json")
    
    def load_parameters(self) -> Dict[str, Any]:
        """Load parameters from configuration file"""
        config_file = self.get_config_file_path()
        if os.path.exists(config_file):
            with open(config_file, 'r') as f:
                config = json.load(f)
                return config.get(self.method_name.lower(), {})
        return {} 