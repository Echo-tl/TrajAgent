"""
LIMP (Location Intent Matching with Prompt) Method Parameter Optimization
"""

import os
import json
import re
from typing import Dict, Any, Tuple, List
from .base_llm_method import BaseLLMMethod


class LIMPMethod(BaseLLMMethod):
    """LIMP method parameter optimization"""
    
    def __init__(self, config_path: str):
        super().__init__("LIMP", config_path)
        
    def get_parameter_description(self) -> str:
        """Get parameter description for LIMP"""
        return """
LIMP (Location Intent Matching with Prompt) Parameters:

1. temperature: Controls randomness in LLM responses for intent prediction.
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
   
7. model_name: Base LLM model to use.
   Options: ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"], Default: "gpt-4o-mini"
   
8. home_threshold: Distance threshold for home location identification.
   Range: 100-1000 (meters), Default: 500
   
9. work_threshold: Distance threshold for work location identification.
   Range: 100-1000 (meters), Default: 500
   
10. time_window: Time window for intent analysis (hours).
    Range: 1-24, Default: 6
    
11. intent_confidence_threshold: Minimum confidence for intent prediction.
    Range: 0.0-1.0, Default: 0.7
    
12. max_retries: Maximum number of retries for LLM calls.
    Range: 1-10, Default: 3
        """
    
    def get_default_parameters(self) -> Dict[str, Any]:
        """Get default parameters for LIMP"""
        return {
            "temperature": 0.0,
            "max_tokens": 3000,
            "top_p": 1.0,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "stop_sequences": ["\n"],
            "model_name": "gpt-4o-mini",
            "home_threshold": 500,
            "work_threshold": 500,
            "time_window": 6,
            "intent_confidence_threshold": 0.7,
            "max_retries": 3
        }
    
    def validate_parameters(self, params: Dict[str, Any]) -> bool:
        """Validate LIMP parameters"""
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
                
            # Validate model_name
            valid_models = ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"]
            if params.get("model_name", "gpt-4o-mini") not in valid_models:
                return False
                
            # Validate location thresholds
            if not (100 <= params.get("home_threshold", 500) <= 1000):
                return False
            if not (100 <= params.get("work_threshold", 500) <= 1000):
                return False
                
            # Validate time window
            if not (1 <= params.get("time_window", 6) <= 24):
                return False
                
            # Validate confidence threshold
            if not (0.0 <= params.get("intent_confidence_threshold", 0.7) <= 1.0):
                return False
                
            # Validate max retries
            if not (1 <= params.get("max_retries", 3) <= 10):
                return False
                
            return True
        except:
            return False
    
    def apply_parameters(self, params: Dict[str, Any]) -> None:
        """Apply LIMP parameters to configuration"""
        config_file = self.get_config_file_path()
        
        config = {
            "limp": {
                "temperature": params.get("temperature", 0.0),
                "max_tokens": params.get("max_tokens", 3000),
                "top_p": params.get("top_p", 1.0),
                "frequency_penalty": params.get("frequency_penalty", 0.0),
                "presence_penalty": params.get("presence_penalty", 0.0),
                "stop_sequences": params.get("stop_sequences", ["\n"]),
                "model_name": params.get("model_name", "gpt-4o-mini"),
                "home_threshold": params.get("home_threshold", 500),
                "work_threshold": params.get("work_threshold", 500),
                "time_window": params.get("time_window", 6),
                "intent_confidence_threshold": params.get("intent_confidence_threshold", 0.7),
                "max_retries": params.get("max_retries", 3)
            }
        }
        
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
    
    def generate_home_work_prompt(self, user_data: Dict, feature: str) -> str:
        """Generate prompt for home and work identification"""
        prompt = f"""Your task is to identify the user's home and work place based on the trajectory data and the features of intent 'At Home' and 'Working'.
        The trajectory data under analysis is as follows: {user_data}.
        Each entry represents a POI-intent pair that the user has visited.
        The meanings of each feature are as follows:
        - Name: POI name
        - Percent: The percentage of times the behavior pattern occurred
        - Time Distribution: The time distribution of visits to the POI with the intent, in the format of (hour, percentage).
        Here are the general and unique features of intent 'At Home' , 'Working' , 'Running errands':{feature}
        Respond using the following JSON format:
        {{
        "home": "home place",
        "work": "work place"
        "reason": "reason for prediction"
        }}
        """
        return prompt
    
    def generate_intent_prompt(self, trajectory: str, home: str, work: str, feature: str, origin_predict: List = None, shot: str = None) -> str:
        """Generate prompt for intent prediction"""
        if shot:
            fill = "Here is a successful case:\n" + str(shot) + "Please learn from this case and optimize the prediction."
        else:
            fill = "Please think step by step carefully and give a more accurate answer."
            
        prompt = f"""Your task is to give intent prediction using trajectory data. Let's think step by step.

        1. Analyze the user's behavior pattern based on the trajectory data.
        2. Consider and think about the name of the POI and the time distribution of visits to the POI with the intent. (This is the trajectory of one person, so thinking about the user's daily routine is important.)
        3. Based on the user's behavior pattern and please consider the features of intent 'At Home', 'Working', 'Running errands', predict the intent of each stay in the trajectory data.

        The trajectory data under analysis is as follows: {trajectory}.

        Each stay in trajectory data is represented as (poi, start time).

        Here's what each element means:
        - poi: the POI the user visited.
        - start time: the time the user arrived at the POI.

        Please judge the function of POI based on its name, time distribution, and features provided. You should take the meaning of each intent as reference, but the final judgment shouldn't be fully rely on that.

        Intent you can choose:['At Home', 'Working', 'Running errands', 'Eating Out', 'Leisure and entertainment', 'Shopping']

        Here's what each intent means:
        - At Home: When the user is at {home}, it is mostly considered as being at home. And Other places are NOT considered as home! 
        - Working: When the user is at {work}, it is mostly considered as working. And Other places are NOT considered as working!
        But, you should still consider the user's behavior pattern, POI_name, and the time the user visited the POI.

        Here are some unique features of intent 'At Home', 'Working', 'Running errands': 
        {feature}

        The origin predict intent is {origin_predict}, which is not good enough.{fill}

        Note: If multiple conditions are met, priority should be given to 'At Home' and 'Running Errands'.

        There are {len(origin_predict) if origin_predict else 0} stays in the trajectory data. So, the output should have {len(origin_predict) if origin_predict else 0} predicted intents.

        Consider step by step, finally respond using the following JSON format (Make sure to have one predicted intent for each stay in the trajectory data, And you have to assign one of the intents to each stay in the trajectory data):
        {{
        "optimize_intent": ["adjusted predicted intents"],
        }}
        """
        return prompt
    
    def parse_home_work_response(self, llm_response: str) -> Tuple[str, str, str]:
        """Parse home and work identification response"""
        try:
            start_pos = llm_response.find('{')
            end_pos = llm_response.rfind('}') + 1
            
            if start_pos != -1 and end_pos != -1:
                json_str = llm_response[start_pos:end_pos]
                data = json.loads(json_str)
                home = data.get('home', '')
                work = data.get('work', '')
                reason = data.get('reason', '')
                return home, work, reason
            else:
                return '', '', ''
        except:
            return '', '', ''
    
    def parse_intent_response(self, llm_response: str, expected_length: int) -> List[str]:
        """Parse intent prediction response"""
        try:
            start_pos = llm_response.find('{')
            end_pos = llm_response.rfind('}') + 1

            if start_pos != -1 and end_pos != -1:
                json_str = llm_response[start_pos:end_pos]
                data = json.loads(json_str)
                optimize_intent = data.get("optimize_intent")
                
                if optimize_intent is not None and len(optimize_intent) == expected_length:
                    return optimize_intent
                else:
                    return []
            else:
                return []
        except:
            return []
    
    def identify_home_and_work(self, llm_model, user_data: Dict, feature: str, max_retries: int = 20) -> Tuple[str, str]:
        """Identify home and work locations using LLM"""
        for attempt in range(max_retries):
            prompt = self.generate_home_work_prompt(user_data, feature)
            response = llm_model(prompt)
            home, work, reason = self.parse_home_work_response(response)
            
            if home and work:
                return home, work
            else:
                print(f"Retrying home/work identification... ({attempt + 1}/{max_retries})")
        
        return '', ''
    
    def predict_intent(self, llm_model, trajectory: str, home: str, work: str, feature: str, 
                      origin_predict: List = None, shot: str = None, max_retries: int = 20) -> List[str]:
        """Predict intent using LLM"""
        for attempt in range(max_retries):
            prompt = self.generate_intent_prompt(trajectory, home, work, feature, origin_predict, shot)
            response = llm_model(prompt)
            predicted_intent = self.parse_intent_response(response, len(origin_predict) if origin_predict else 0)
            
            if predicted_intent:
                return predicted_intent
            else:
                print(f"Retrying intent prediction... ({attempt + 1}/{max_retries})")
        
        return [] 