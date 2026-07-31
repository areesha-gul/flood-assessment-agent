"""
Model loading and inference for flood assessment VQA.
"""

import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration, BitsAndBytesConfig
from PIL import Image
from typing import Optional


class FloodVQAModel:
    """LLaVA-based model for flood VQA inference."""
    
    def __init__(self, model_id: str = "llava-hf/llava-1.5-7b-hf", use_4bit: bool = True):
        """
        Initialize the VQA model.
        
        Args:
            model_id: HuggingFace model identifier
            use_4bit: Whether to use 4-bit quantization (for lower memory usage)
        """
        self.model_id = model_id
        self.use_4bit = use_4bit
        
        print(f"Loading {model_id}...")
        
        # Setup quantization config if needed
        quantization_config = None
        if use_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4"
            )
        
        # Load processor and model
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = LlavaForConditionalGeneration.from_pretrained(
            model_id,
            quantization_config=quantization_config,
            device_map="auto",
            torch_dtype=torch.float16
        )
        
        print("✅ Model loaded!")
    
    def answer_question(
        self, 
        image_path: str, 
        question: str,
        question_type: str = None,
        max_tokens: int = 30
    ) -> str:
        """
        Answer a question about an image.
        
        Args:
            image_path: Path to the image file
            question: Question to answer
            question_type: Type of question (count, yesno, environment) for prompt routing
            max_tokens: Maximum number of tokens to generate
            
        Returns:
            Answer string
        """
        image = Image.open(image_path).convert("RGB")
        
        # Create question-type-aware prompt
        if question_type:
            prompt = self._build_prompt(question, question_type)
        else:
            prompt = f"USER: <image>\n{question}\nASSISTANT:"
        
        # Process inputs
        inputs = self.processor(
            text=prompt, 
            images=image, 
            return_tensors="pt"
        ).to(self.model.device)
        
        # Generate answer
        with torch.no_grad():
            output = self.model.generate(
                **inputs, 
                max_new_tokens=max_tokens, 
                do_sample=False
            )
        
        # Decode answer
        answer = self.processor.decode(output[0], skip_special_tokens=True)
        answer = answer.split("ASSISTANT:")[-1].strip()
        
        return answer
    
    def _build_prompt(self, question: str, question_type: str) -> str:
        """
        Build a question-type-aware prompt for LLaVA.
        Constraining the output format improves accuracy.
        
        Args:
            question: The question text
            question_type: Type of question (count, yesno, environment)
            
        Returns:
            Formatted prompt string
        """
        if question_type == "count":
            return (
                f"USER: <image>\n"
                f"Look carefully at every part of this aerial flood image. "
                f"{question} "
                f"Count each one individually. Reply with ONLY a single integer number, nothing else.\n"
                f"ASSISTANT:"
            )
        elif question_type == "yesno":
            return (
                f"USER: <image>\n"
                f"{question} "
                f"Reply with ONLY 'yes' or 'no', nothing else.\n"
                f"ASSISTANT:"
            )
        elif question_type == "environment":
            return (
                f"USER: <image>\n"
                f"{question} "
                f"Reply with ONLY one word: 'urban' or 'rural', nothing else.\n"
                f"ASSISTANT:"
            )
        else:
            return f"USER: <image>\n{question}\nASSISTANT:"
