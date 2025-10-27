from typing import Dict, Any, List
from decimal import Decimal
from dataclasses import dataclass

# Constants
MILLION = 1_000_000

# JSON data as a dictionary (inserted directly here for simplicity)
MODEL_COSTS = {
  "flotorch/nova-lite": {"input": 0.06, "output": 0.24},
  "flotorch/nova-micro": {"input": 0.035, "output": 0.14},
  "flotorch/nova-pro": {"input": 0.80, "output": 3.20},
  "flotorch/nova-premier": {"input": 2.50, "output": 12.50},
  "flotorch/deepseek-chat": {"input": 0.07, "output": 1.10},
  "flotorch/gpt-4o": {"input": 2.50, "output": 10.00},
  "flotorch/gpt-4o-mini": {"input": 0.15, "output": 0.60},
  "flotorch/o1-mini": {"input": 1.10, "output": 4.40},
  "flotorch/o1-preview": {"input": 15.00, "output": 60.00},
  "flotorch/gemini-flash-2o": {"input": 0.10, "output": 0.40},
  "flotorch/gemini-pro-2-5": {"input": 1.25, "output": 10.00},
  "flotorch/claude-3-5-sonnet": {"input": 3.00, "output": 15.00},
  "flotorch/claude-3-5-haiku": {"input": 0.80, "output": 4.00},
  "flotorch/claude-3-7-sonnet": {"input": 3.00, "output": 15.00},
  "flotorch/llama3-2-11b-instruct": {"input": 0.16, "output": 0.16},
  "flotorch/llama-4-scout": {"input": 0.17, "output": 0.66},
  "flotorch/llama-4-maverick": {"input": 0.24, "output": 0.97},
  "flotorch/claude-4-sonnet": {"input": 3.00, "output": 15.00},
  "flotorch/openai-gpt-5": {"input": 1.25, "output": 10.00},
  "flotorch/gemini-2-5-flash": {"input": 0.30, "output": 2.50},
  "flotorch/gpt-oss-20b": {"input": 0.35, "output": 0.30},
  "flotorch/gpt-oss-120b": {"input": 0.15, "output": 0.60}
}

@dataclass
class MetricsData:
    cost: Decimal
    latency: float
    input_tokens: int
    output_tokens: int

def extract_metadata_metrics(metadata: Dict[str, Any]) -> MetricsData:
    return MetricsData(
        input_tokens=metadata.get("inputTokens", 0),
        output_tokens=metadata.get("outputTokens", 0),
        latency=float(metadata.get("latencyMs", 0)),
        cost=Decimal('0.0000')
    )

def calculate_bedrock_inference_cost(input_tokens: int, output_tokens: int, inference_model: str, aws_region: str = None):
    """
    Calculate inference cost using static JSON dictionary (MODEL_COSTS)
    """
    if inference_model not in MODEL_COSTS:
        raise ValueError(f"Model '{inference_model}' not found in MODEL_COSTS")

    input_price_per_million = MODEL_COSTS[inference_model]["input"]
    output_price_per_million = MODEL_COSTS[inference_model]["output"]

    input_actual_cost = (input_price_per_million * float(input_tokens)) / MILLION
    output_actual_cost = (output_price_per_million * float(output_tokens)) / MILLION

    return input_actual_cost + output_actual_cost

def calculate_cost_and_latency_metrics(inference_data: List[Dict[str, Any]], inference_model: str, aws_region: str = None):
    if isinstance(inference_data, list):
        total_cost = Decimal('0.0000')
        total_latency = 0.0
        item_count = 0
    
        for item_data in inference_data:
            if not isinstance(item_data, dict) or "metadata" not in item_data:
                continue

            metadata = item_data["metadata"]
            metrics = extract_metadata_metrics(metadata)

            # compute costs
            input_price_per_million = MODEL_COSTS[inference_model]["input"]
            output_price_per_million = MODEL_COSTS[inference_model]["output"]

            input_cost = (input_price_per_million * float(metrics.input_tokens)) / MILLION
            output_cost = (output_price_per_million * float(metrics.output_tokens)) / MILLION
            item_cost = input_cost + output_cost

            # 🔥 update metadata so your CSV sees nonzero values
            metadata["input_cost"] = input_cost
            metadata["output_cost"] = output_cost
            metadata["total_cost"] = item_cost

            # aggregate totals
            total_cost += Decimal(str(item_cost))
            total_latency += metrics.latency
            item_count += 1

        if item_count > 0:
            return {
                'inference_cost': float(total_cost),
                'average_inference_cost': float(total_cost / item_count),
                'latency': total_latency,
                'average_latency': total_latency / item_count,
                'processed_items': item_count
            }
        else:
            return {
                'cost': 0.0,
                'average_cost': 0.0,
                'latency': 0.0,
                'average_latency': 0.0,
                'processed_items': 0
            }
