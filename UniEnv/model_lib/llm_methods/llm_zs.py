"""
LLM-ZS (Zero-Shot) Method Parameter Optimization
"""

import os
import json
import re
from typing import Dict, Any, Tuple, List
from .base_llm_method import BaseLLMMethod
import json_repair
from data_augmentation.utils.base_llm import LLMWrapper


class LLMZSMethod(BaseLLMMethod):
    """LLM Zero-Shot method parameter optimization"""
    
    def __init__(self, config_path: str):
        super().__init__("LLM-ZS", config_path)
        # Initialize LLM instance
        self.llm = LLMWrapper(
            temperature=0,
            max_tokens=3000,
            model_name="llama3.1-405b",
            platform="DeepInfra",
            model_kwargs={"stop": "\n"},
        )
        
    def get_parameter_description(self) -> str:
        """Get parameter description for LLM-ZS"""
        return """
LLM-ZS (Zero-Shot) Parameters:

1. temperature: Controls randomness in LLM responses. Lower values make responses more deterministic.
   Range: 0.0-1.0, Default: 0.0
   
2. max_tokens: Maximum number of tokens in LLM response.
   Range: 100-3000, Default: 3000
   
3. top_p: Controls diversity via nucleus sampling.
   Range: 0.0-1.0, Default: 1.0
   
4. frequency_penalty: Reduces repetition in responses.
   Range: 0.0-2.0, Default: 0.0
   
5. presence_penalty: Encourages new topics in responses.
   Range: 0.0-2.0, Default: 0.0
   
6. stop_sequences: Custom stop sequences for response generation.
   Type: List[str], Default: ["\n"]
        """
    
    def get_default_parameters(self) -> Dict[str, Any]:
        """Get default parameters for LLM-ZS"""
        return {
            "temperature": 0.0,
            "max_tokens": 3000,
            "top_p": 1.0,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "stop_sequences": ["\n"]
        }
    
    def validate_parameters(self, params: Dict[str, Any]) -> bool:
        """Validate LLM-ZS parameters"""
        try:
            # Validate temperature
            if not (0.0 <= params.get("temperature", 0.0) <= 1.0):
                return False
                
            # Validate max_tokens
            if not (100 <= params.get("max_tokens", 3000) <= 3000):
                return False
                
            # Validate top_p
            if not (0.0 <= params.get("top_p", 1.0) <= 1.0):
                return False
                
            # Validate penalties
            if not (0.0 <= params.get("frequency_penalty", 0.0) <= 2.0):
                return False
            if not (0.0 <= params.get("presence_penalty", 0.0) <= 2.0):
                return False
                
            return True
        except:
            return False
    
    def apply_parameters(self, params: Dict[str, Any]) -> None:
        """Apply LLM-ZS parameters to configuration"""
        config_file = self.get_config_file_path()
        
        config = {
            "llm_zs": {
                "temperature": params.get("temperature", 0.0),
                "max_tokens": params.get("max_tokens", 3000),
                "top_p": params.get("top_p", 1.0),
                "frequency_penalty": params.get("frequency_penalty", 0.0),
                "presence_penalty": params.get("presence_penalty", 0.0),
                "stop_sequences": params.get("stop_sequences", ["\n"])
            }
        }
        
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
    
    def generate_prompt(self, trajectory_data: Dict, origin_pred: List = None, shot: str = None) -> str:
        """Generate prompt for LLM-ZS method"""
        if shot:
            op_part = f"The origin prediction is {origin_pred}.Here is a successful case for optimization:\n" + str(shot) + "\n" + "Please optimize the prediction."
        elif origin_pred:
            op_part = f"The origin prediction is {origin_pred}, which is not good enough. Please improve it."
        else:
            op_part = ""
            
        prompt = f"""
        Your task is to predict <next_place_id> in <target_stay>, a location with an unknown ID, while temporal data is available.

        Predict <next_place_id> by considering:
        1. The user's activity trends gleaned from <historical_stays> and the current activities from <context_stays>.
        2. Temporal details (start_time and day_of_week) of the target stay, crucial for understanding activity variations.

        Present your answer in a JSON object with:
        "prediction" (IDs of the five most probable places, ranked by probability) and "reason" (a concise justification for your prediction).
        
        The data:
            <historical_stays> [Format: (start_time, day_of_week, POIID)]: {[[item[0],item[1],item[3]] for item in trajectory_data['historical_stays']]}
            <context_stays> [Format: (start_time, day_of_week, POIID)]: {[[item[0],item[1],item[3]] for item in trajectory_data['context_stays']]}
            <target_stay> [Format: (start_time, day_of_week)]: ({trajectory_data['target_stay'][0]}, <next_place_id>)
        {op_part}
        """
        return prompt
 # {[trajectory_data['target_stay'][0], trajectory_data['target_stay'][1]]}   
    def parse_prediction(self, llm_response: str) -> Tuple[List, str]:
        """Parse LLM response for LLM-ZS method"""
        # parse_prompt = f"""
        # Please parse the standard format output from the original output. Do not output any other text.
        # <Stardard format> 
        # a JSON object with:
        # "prediction" (IDs of the five most probable places ranked by probability, in List format) and "reason" (a concise justification for your prediction).
        # <Original output>
        # {llm_response}
        # Please directly output the standard format output. Do not output any other contents.
        # """
        # parse_response = self.llm.get_response(prompt_text = parse_prompt)
        try:
            # # Extract JSON from response
            # start_pos = llm_response.find('{')
            # end_pos = llm_response.rfind('}') + 1
            
            # if start_pos != -1 and end_pos != -1:
            #     json_str = llm_response[start_pos:end_pos]
            #     data = json.loads(json_str)
            #     prediction = data.get('prediction', [])
            #     reason = data.get('reason', '')
            #     return prediction, reason
            # else:
            #     # Fallback: try to extract prediction using regex
            #     prediction = self._extract_prediction_regex(llm_response)
            #     return prediction, ""
            data = json_repair.loads(llm_response)
            prediction = data.get('prediction', [])
            reason = data.get('reason', '')
            return prediction, reason
        except:
            # Fallback: try to extract prediction using regex
            prediction = self._extract_prediction_regex(llm_response)
            return prediction, ""
    
    def _extract_prediction_regex(self, text: str) -> List:
        """Extract prediction using regex as fallback"""
        match = re.search(r'[Pp]rediction(.*?)[Rr]eason', text, re.DOTALL)
        if match:
            prediction_text = match.group(1)
            # Extract all IDs
            place_ids = re.findall(r'\b[0-9a-f]{24}\b', prediction_text)
            return place_ids
        else:
            return [] 