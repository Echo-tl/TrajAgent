"""
LLMMove Method Parameter Optimization
"""

import os
import json
import re
from typing import Dict, Any, Tuple, List
from .base_llm_method import BaseLLMMethod


class LLMMoveMethod(BaseLLMMethod):
    """LLMMove method parameter optimization"""
    
    def __init__(self, config_path: str):
        super().__init__("LLMMove", config_path)
        
    def get_parameter_description(self) -> str:
        """Get parameter description for LLMMove"""
        return """
LLMMove Parameters:

1. temperature: Controls randomness in LLM responses for movement prediction.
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
   
8. history_length: Number of historical trajectory points to consider.
   Range: 5-50, Default: 20
   
9. context_length: Number of context trajectory points to consider.
   Range: 3-10, Default: 6
   
10. prediction_top_k: Number of top predictions to return.
    Range: 1-10, Default: 5
        """
    
    def get_default_parameters(self) -> Dict[str, Any]:
        """Get default parameters for LLMMove"""
        return {
            "temperature": 0.0,
            "max_tokens": 3000,
            "top_p": 1.0,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "stop_sequences": ["\n"],
            "model_name": "gpt-4o-mini",
            "history_length": 20,
            "context_length": 6,
            "prediction_top_k": 5
        }
    
    def validate_parameters(self, params: Dict[str, Any]) -> bool:
        """Validate LLMMove parameters"""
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
                
            # Validate trajectory parameters
            if not (5 <= params.get("history_length", 20) <= 50):
                return False
            if not (3 <= params.get("context_length", 6) <= 10):
                return False
            if not (1 <= params.get("prediction_top_k", 5) <= 10):
                return False
                
            return True
        except:
            return False
    
    def apply_parameters(self, params: Dict[str, Any]) -> None:
        """Apply LLMMove parameters to configuration"""
        config_file = self.get_config_file_path()
        
        config = {
            "llmmove": {
                "temperature": params.get("temperature", 0.0),
                "max_tokens": params.get("max_tokens", 3000),
                "top_p": params.get("top_p", 1.0),
                "frequency_penalty": params.get("frequency_penalty", 0.0),
                "presence_penalty": params.get("presence_penalty", 0.0),
                "stop_sequences": params.get("stop_sequences", ["\n"]),
                "model_name": params.get("model_name", "gpt-4o-mini"),
                "history_length": params.get("history_length", 20),
                "context_length": params.get("context_length", 6),
                "prediction_top_k": params.get("prediction_top_k", 5)
            }
        }
        
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
    
    def generate_prompt(self, trajectory_data: Dict, candidate_pois: Dict, origin_pred: List = None, shot: str = None) -> str:
        """Generate prompt for LLMMove method"""
        if shot:
            op_part = "Here is a successful case:\n" + str(shot) + "Please learn from this case and optimize the prediction."
        elif origin_pred:
            op_part = f"The origin prediction is {origin_pred}, which is not good enough. Please improve it."
        else:
            op_part = ""
            
        prompt = f"""\
        <long-term check-ins> [Format: (POIID, Category)]: {[(item[3],item[2]) for item in trajectory_data['historical_stays']]}
        <recent check-ins> [Format: (POIID, Category)]: {[(item[3],item[2]) for item in trajectory_data['context_stays']]}
        <candidate set> [Format: (POIID, Distance, Category)]: {[(item['poi'], item.get('distance', 0), item['cat']) for _, item in candidate_pois.items()]}
        Your task is to recommend a user's next point-of-interest (POI) from <candidate set> based on his/her trajectory information.
        The trajectory information is made of a sequence of the user's <long-term check-ins> and a sequence of the user's <recent check-ins> in chronological order.
        Now I explain the elements in the format. "POIID" refers to the unique id of the POI, "Distance" indicates the distance (kilometers) between the user and the POI, and "Category" shows the semantic information of the POI.

        Requirements:
        1. Consider the long-term check-ins to extract users' long-term preferences since people tend to revisit their frequent visits.
        2. Consider the recent check-ins to extract users' current perferences.
        3. Consider the "Distance" since people tend to visit nearby pois.
        4. Consider which "Category" the user would go next for long-term check-ins indicates sequential transitions the user prefer.

        Please organize your answer in a JSON object containing following keys:
        "prediction" (10 distinct POIIDs of the ten most probable places in descending order of probability), and "reason" (a concise explanation that supports your recommendation according to the requirements). Do not include line breaks in your output.
        {op_part}
        """
        return prompt
    
    def parse_prediction(self, llm_response: str) -> Tuple[List, str]:
        """Parse LLM response for LLMMove method"""
        try:
            # Try to parse as JSON first
            start_pos = llm_response.find('{')
            end_pos = llm_response.rfind('}') + 1
            
            if start_pos != -1 and end_pos != -1:
                json_str = llm_response[start_pos:end_pos]
                data = json.loads(json_str)
                prediction = data.get('prediction', [])
                reason = data.get('reason', '')
                return prediction, reason
            else:
                # Try to extract using regex
                prediction = self._extract_prediction_regex(llm_response)
                return prediction, ""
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
    
    def filter_candidate_pois(self, all_pois: Dict, target_position: List, max_distance: float = 5.0, max_candidates: int = 99) -> Dict:
        """Filter candidate POIs based on distance and limit"""
        candidate_pois = {}
        count = 0
        
        for poi_id, poi_info in all_pois.items():
            if count >= max_candidates:
                break
                
            # Calculate distance (assuming poi_info has 'pos' with [lat, lon])
            if 'pos' in poi_info and len(poi_info['pos']) >= 2:
                distance = self._calculate_distance(
                    poi_info['pos'][1], poi_info['pos'][0],  # poi lat, lon
                    target_position[1], target_position[0]    # target lat, lon
                )
                
                if distance < max_distance:
                    poi_info['distance'] = distance
                    candidate_pois[poi_id] = poi_info
                    count += 1
        
        return candidate_pois
    
    def _calculate_distance(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Calculate haversine distance between two points"""
        from math import radians, cos, sin, asin, sqrt
        
        lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = sin(dlat / 2)**2 + cos(lat1) * cos(lat2) * sin(dlon / 2)**2
        c = 2 * asin(sqrt(a))
        radius = 6371.0  # Earth's radius in kilometers
        distance = radius * c
        return distance 