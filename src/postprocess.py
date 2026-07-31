"""
Answer postprocessing and scoring utilities.
"""

import re


def postprocess_answer(raw_answer: str, question_type: str) -> str:
    """
    Clean model output to match ground truth format.
    
    Args:
        raw_answer: Raw model output
        question_type: Type of question (count, yesno, environment)
        
    Returns:
        Cleaned answer string
    """
    # Extract just the assistant's reply
    if "ASSISTANT:" in raw_answer:
        answer = raw_answer.split("ASSISTANT:")[-1].strip()
    else:
        answer = raw_answer.strip()
    
    # Remove common trailing garbage
    answer = answer.split("\n")[0].strip()
    answer = answer.split(".")[0].strip()
    answer = answer.lower()
    
    if question_type == "count":
        # Extract first number found in the response
        numbers = re.findall(r'\d+', answer)
        if numbers:
            return str(int(numbers[0]))  # normalize e.g. "07" -> "7"
        return "0"  # fallback
    
    elif question_type == "yesno":
        if "yes" in answer:
            return "yes"
        elif "no" in answer:
            return "no"
        return answer
    
    elif question_type == "environment":
        if "urban" in answer or "city" in answer or "town" in answer:
            return "urban"
        elif "rural" in answer or "village" in answer or "farm" in answer:
            return "rural"
        return answer
    
    return answer


def is_correct(prediction: str, ground_truth: str, question_type: str, lenient: bool = False) -> bool:
    """
    Check if prediction is correct.
    
    Args:
        prediction: Model prediction
        ground_truth: Ground truth answer
        question_type: Type of question
        lenient: If True, allow ±1 tolerance for counting questions
        
    Returns:
        True if correct, False otherwise
    """
    pred = str(prediction).strip().lower()
    gt = str(ground_truth).strip().lower()
    
    if pred == gt:
        return True
    
    if lenient and question_type == "count":
        try:
            pred_int = int(pred)
            gt_int = int(gt)
            return abs(pred_int - gt_int) <= 1
        except ValueError:
            return False
    
    return False
