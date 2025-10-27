from typing import Any, Dict, List, Optional
import re
import time
import requests
import tqdm
import json

import boto3
from botocore.exceptions import BotoCoreError, ClientError

# Custom exceptions (make sure these are defined somewhere in your codebase)
class AuthenticationError(Exception):
    pass

class RequestError(Exception):
    pass



from concurrent.futures import ThreadPoolExecutor, as_completed
import tqdm

class CustomEvaluator():
    """
    Evaluator that uses RAGAS metrics to score RAG-based QA performance.
    """

    def __init__(self, evaluator_llm_info):
        self.evaluator_llm = evaluator_llm_info.get('eval_retrieval_model', '')
        self.temperature = evaluator_llm_info.get('temp_retrieval_llm', 0.1)
        self.pvalue = evaluator_llm_info.get('pvalue_retrieval_llm', 0.1)
        prompt_file_path = './data/eval_prompt.json'
        with open(prompt_file_path, 'r') as f:
            self.prompt = json.load(f)
        self.client = boto3.client("bedrock-runtime", region_name=evaluator_llm_info['aws_region'])

    def _load_system_prompt(self, item) -> str:
        prompt = self.prompt['eval_prompt']
        question = item.get('question', '')
        ground_truth = item.get('expected_answer', '')
        prediction = item.get('generated_answer', '')
        return prompt.format(user_query=question, ground_truth=ground_truth, prediction=prediction)

    def create_payload(self, prompt: str) -> Dict[str, Any]:
        return [
            {
                "role": "user",
                "content": [{"text": prompt}]
            }
        ]

    def parse_response(self, response: str) -> Dict:
        try:
            matches = re.findall(r"{([^}]*)}", response)
            json_like = "{" + matches[-1] + "}" if matches else response

            score_match = re.search(r'"score"\s*:\s*(\d+)', json_like)
            score = int(score_match.group(1)) if score_match else -1

            explanation_match = re.search(r'"explanation"\s*:\s*"(.+?)"', json_like)
            explanation = explanation_match.group(1).strip() if explanation_match else json_like.strip()

            refusal_phrases = [
                "can't answer based on the provided information",
                "cannot answer based on the information provided",
                "insufficient information",
                "not enough information",
                "unable to answer",
                "does not have enough information",
                "no sufficient data",
                "refuse to answer",
            ]
            if any(phrase in explanation.lower() for phrase in refusal_phrases):
                return {"message": explanation, "score": -1}

            if score in (0, 1):
                return {"message": explanation, "score": score}
            else:
                return {"message": explanation, "score": -1}

        except Exception as e:
            print(f"Parsing Error with resp: {response}")
            print(f"Error: {e}")
            return {"message": response.strip(), "score": -1}

    def _make_api_request(self, payload: Dict) -> Dict:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.client.converse(
                    modelId=self.evaluator_llm,
                    messages=payload,
                    inferenceConfig={
                        "temperature": self.temperature,
                        "topP": self.pvalue,
                    },
                )
                return response["output"]["message"]["content"][0]["text"]
            except ClientError as e:
                error_code = e.response["Error"]["Code"]
                if error_code in ["UnrecognizedClientException", "AccessDeniedException"]:
                    raise AuthenticationError("Invalid or unauthorized API credentials.") from e
                print(f"Attempt {attempt + 1} failed with client error: {e}")
            except BotoCoreError as e:
                print(f"Attempt {attempt + 1} failed with botocore error: {e}")
            except Exception as e:
                print(f"Attempt {attempt + 1} failed with unknown error: {e}")

            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
        raise RequestError("All retry attempts failed.")

    def _evaluate_single(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Helper to evaluate a single record."""
        try:
            prompt = self._load_system_prompt(item)
            payload = self.create_payload(prompt)
            response = self._make_api_request(payload)
            item['response'] = self.parse_response(response)
        except Exception as e:
            item['response'] = {"message": f"Error: {e}", "score": -1}
        return item

    def evaluate(self, data: List[Dict[str, Any]], max_workers: int = 5) -> List[Dict[str, Any]]:
        """Run evaluation in parallel."""
        results = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(self._evaluate_single, d): d for d in data}
            for future in tqdm.tqdm(as_completed(futures), total=len(futures), desc="Processing"):
                results.append(future.result())
        return results

    def evaluate_results(self, results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, int]]:
        final_results = {}
        for _id, result in results.items():
            count_correct = sum(1 for item in result if item['response']['score'] == 1)
            count_incorrect = sum(1 for item in result if item['response']['score'] == 0)
            count_unanswerable = sum(1 for item in result if item['response']['score'] == -1)
            final_results[_id] = {
                "correct": count_correct,
                "incorrect": count_incorrect,
                "unanswerable": count_unanswerable,
                "total": len(result)
            }
        return final_results
