from pydantic import BaseModel
from flotorch_core.chunking.chunking import Chunk
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from typing import Any, Dict, List, Union
import logging

# --- Setup logging ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


class Question(BaseModel):
    question: str
    answer: Union[int, str]

    def get_chunk(self) -> Chunk:
        return Chunk(data=self.question)


def process_single_question(
    question: Question,
    exp_config_data: Dict[str, Any],
    vector_storage: Any,
    reranker: Any,
    inferencer: Any
) -> Dict[str, Any]:
    """
    Process a single question using vector storage, reranker, and inferencer.
    """
    try:
        inference_response: Dict[str, Any] = {}

        # Convert question to chunk and fetch documents
        question_chunk = question.get_chunk()
        response = vector_storage.search(question_chunk, int(exp_config_data.get("knn_num", 5)))
        vector_response = response.to_json()["result"]

        # Rerank if enabled
        if reranker:
            vector_response = reranker.rerank_documents(question_chunk.data, vector_response)

        # Generate inference result
        metadata, answer = inferencer.generate_text(question.question, vector_response)

        inference_response["metadata"] = metadata
        inference_response["generated_answer"] = answer
        inference_response["expected_answer"] = question.answer
        inference_response["question"] = question.question
        inference_response["retrieved_contexts"] = vector_response
        return inference_response

    except Exception as e:
        logging.error(f"Error processing question: {question.question}. Error: {str(e)}")
        return {
            "metadata": {"error": str(e)},
            "generated_answer": "Failed to process question",
            "expected_answer": question.answer,
            "question": question.question,
            "retrieved_contexts": []
        }


def rag_with_flotorch(
    exp_config_data: Dict[str, Any],
    vector_storage: Any,
    reranker: Any,
    inferencer: Any,
    questions: List[Question]
) -> List[Dict[str, Any]]:
    """
    Run RAG pipeline on a list of questions concurrently.
    """
    responses_list: List[Dict[str, Any]] = []
    max_workers = int(exp_config_data.get("max_workers", 8))

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(process_single_question, question, exp_config_data, vector_storage, reranker, inferencer)
            for question in questions
        ]

        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing Questions"):
            try:
                result = future.result(timeout=60)  # configurable timeout
                responses_list.append(result)
            except Exception as e:
                logging.error(f"Future execution failed: {str(e)}")
                responses_list.append({"metadata": {"error": str(e)}})

    return responses_list
