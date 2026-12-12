# LLM Methods Parameter Optimization

This directory contains separate implementations for different LLM-based methods to enable parameter optimization using `param_agent_run.py`.

## Supported Methods

### 1. LLM-ZS (Zero-Shot)
- **Purpose**: Zero-shot location prediction using LLM
- **Key Parameters**: temperature, max_tokens, top_p, frequency_penalty, presence_penalty, stop_sequences, model_name
- **Use Case**: When you want to use LLM for location prediction without fine-tuning

### 2. LLMMove
- **Purpose**: LLM-based movement prediction with trajectory context
- **Key Parameters**: All LLM-ZS parameters plus history_length, context_length, prediction_top_k
- **Use Case**: When you have historical trajectory data and want to predict next locations

### 3. LIMP (Location Intent Matching with Prompt)
- **Purpose**: Location intent prediction using LLM with home/work identification
- **Key Parameters**: All LLM-ZS parameters plus home_threshold, work_threshold, time_window, intent_confidence_threshold, max_retries
- **Use Case**: When you want to predict user intents (home, work, shopping, etc.) from trajectory data

## Directory Structure

```
param_optimize/llm_methods/
├── __init__.py              # Module initialization
├── base_llm_method.py       # Base class for all LLM methods
├── llm_zs.py               # LLM-ZS implementation
├── llmmove.py              # LLMMove implementation
├── limp.py                 # LIMP implementation
├── example_usage.py        # Example usage script
└── README.md              # This file
```

## Usage

### Basic Usage

```python
from UniEnv.model_lib.llm_methods import LLMZSMethod, LLMMoveMethod, LIMPMethod

# Create method instance
args = your_args_object
llm_zs = LLMZSMethod(args)

# Get parameter description
print(llm_zs.get_parameter_description())

# Get default parameters
default_params = llm_zs.get_default_parameters()

# Validate parameters
is_valid = llm_zs.validate_parameters(default_params)

# Train and evaluate
score, result_info = llm_zs.train_and_evaluate(default_params)
```

### Using with param_agent_run.py

The `param_agent_run.py` has been modified to automatically detect LLM methods and use the appropriate implementation:

```bash
# For LLM-ZS
python param_agent_run.py --model LLMZS --dataset gowalla --city test_city

# For LLMMove
python param_agent_run.py --model LLMMove --dataset gowalla --city test_city

# For LIMP
python param_agent_run.py --model LIMP --dataset gowalla --city test_city
```

## Parameter Optimization

Each method supports parameter optimization through the following interface:

### Common Parameters (All Methods)
- `temperature`: Controls randomness (0.0-1.0)
- `max_tokens`: Maximum response length (100-3000)
- `top_p`: Nucleus sampling parameter (0.0-1.0)
- `frequency_penalty`: Reduces repetition (0.0-2.0)
- `presence_penalty`: Encourages new topics (0.0-2.0)
- `stop_sequences`: Custom stop sequences
- `model_name`: Base LLM model

### Method-Specific Parameters

#### LLMMove
- `history_length`: Historical trajectory points (5-50)
- `context_length`: Context trajectory points (3-10)
- `prediction_top_k`: Number of top predictions (1-10)

#### LIMP
- `home_threshold`: Home location distance threshold (100-1000m)
- `work_threshold`: Work location distance threshold (100-1000m)
- `time_window`: Intent analysis time window (1-24h)
- `intent_confidence_threshold`: Minimum confidence (0.0-1.0)
- `max_retries`: Maximum LLM call retries (1-10)

## Configuration Files

Each method creates its own configuration file:
- `llm_zs_config.json` for LLM-ZS
- `llmmove_config.json` for LLMMove
- `limp_config.json` for LIMP

## Example

Run the example script to see all methods in action:

```bash
cd param_optimize/llm_methods
python example_usage.py
```

This will test all three methods and show their parameter descriptions, default values, and validation.

## Integration with Existing Code

The new LLM methods integrate seamlessly with the existing parameter optimization framework:

1. **Automatic Detection**: `param_agent_run.py` automatically detects LLM methods
2. **Parameter Validation**: Each method validates its own parameters
3. **Configuration Management**: Parameters are saved to method-specific config files
4. **Result Tracking**: Results are saved with method-specific naming

## Future Extensions

To add a new LLM method:

1. Create a new class inheriting from `BaseLLMMethod`
2. Implement the required abstract methods
3. Add the method to the `__init__.py` imports
4. Update `param_agent_run.py` to handle the new method

Example:
```python
class NewLLMMethod(BaseLLMMethod):
    def __init__(self, args):
        super().__init__("NewLLM", args)
    
    def get_parameter_description(self):
        return "Description of new method parameters"
    
    # Implement other required methods...
``` 