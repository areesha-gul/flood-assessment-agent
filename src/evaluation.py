"""
Evaluation utilities for flood VQA model.
"""

import random
from typing import List, Dict, Tuple
from tqdm import tqdm
from .postprocess import postprocess_answer, is_correct


class VQAEvaluator:
    """Evaluate VQA model performance."""
    
    def __init__(self, model):
        """
        Initialize evaluator.
        
        Args:
            model: FloodVQAModel instance
        """
        self.model = model
    
    def evaluate(
        self, 
        samples: List[Dict[str, str]],
        num_samples: int = None,
        random_seed: int = 42,
        lenient: bool = False,
        verbose: bool = True
    ) -> Tuple[List[Dict], float]:
        """
        Evaluate model on VQA samples.
        
        Args:
            samples: List of sample dictionaries from dataloader
            num_samples: Number of samples to evaluate (None = all)
            random_seed: Random seed for sampling
            lenient: Use lenient scoring (±1 for counts)
            verbose: Whether to print results
            
        Returns:
            Tuple of (results list, accuracy percentage)
        """
        # Sample if needed
        if num_samples and num_samples < len(samples):
            random.seed(random_seed)
            eval_samples = random.sample(samples, num_samples)
        else:
            eval_samples = samples
        
        results = []
        correct = 0
        
        if verbose:
            print(f"\n{'='*100}")
            print(f"{'Image ID':<20} {'Question':<35} {'Ground Truth':<20} {'Prediction':<20} {'Match'}")
            print(f"{'='*100}\n")
        
        # Run evaluation
        for sample in tqdm(eval_samples, desc="Evaluating", disable=not verbose):
            image_name = sample["image_name"]
            question = sample["question"]
            question_type = sample.get("question_type", "")
            ground_truth = sample["answer"]
            
            # Get raw prediction
            raw_prediction = self.model.answer_question(
                sample["image_path"], 
                question,
                question_type=question_type
            )
            
            # Postprocess answer
            prediction = postprocess_answer(raw_prediction, question_type)
            
            # Check correctness
            correct_flag = is_correct(prediction, ground_truth, question_type, lenient=lenient)
            if correct_flag:
                correct += 1
            
            results.append({
                "image_name": image_name,
                "question": question,
                "question_type": question_type,
                "ground_truth": ground_truth,
                "prediction": prediction,
                "correct": correct_flag
            })
            
            # Print result
            if verbose:
                q_short = question[:32] + "..." if len(question) > 35 else question
                gt_short = ground_truth[:17] + "..." if len(ground_truth) > 20 else ground_truth
                pred_short = prediction[:17] + "..." if len(prediction) > 20 else prediction
                match_symbol = "✓" if correct_flag else "✗"
                
                print(f"{image_name:<20} {q_short:<35} {gt_short:<20} {pred_short:<20} {match_symbol}")
        
        # Calculate accuracy
        accuracy = (correct / len(eval_samples)) * 100
        
        if verbose:
            mode = "Lenient" if lenient else "Strict"
            print(f"\n{'='*100}")
            print(f"{mode} Accuracy: {correct}/{len(eval_samples)} = {accuracy:.2f}%")
            print(f"{'='*100}")
        
        return results, accuracy
    
    def analyze_by_question_type(
        self, 
        results: List[Dict],
        question_types: List[str]
    ) -> Dict[str, Dict]:
        """
        Analyze accuracy by question type.
        
        Args:
            results: List of result dictionaries from evaluate()
            question_types: List of question texts to analyze
            
        Returns:
            Dictionary mapping question -> {correct, total, accuracy}
        """
        analysis = {}
        
        for question in question_types:
            q_results = [r for r in results if r['question'] == question]
            if q_results:
                correct = sum(1 for r in q_results if r['correct'])
                total = len(q_results)
                accuracy = (correct / total) * 100
                
                analysis[question] = {
                    'correct': correct,
                    'total': total,
                    'accuracy': accuracy
                }
        
        return analysis
