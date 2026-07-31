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
        improved_prompting: bool = True,
        max_tokens: int = 20
    ) -> str:
        """
        Answer a question about an image.
        
        Args:
            image_path: Path to the image file
            question: Question to answer
            improved_prompting: Use task-specific prompting for better accuracy
            max_tokens: Maximum number of tokens to generate
            
        Returns:
            Answer string
        """
        image = Image.open(image_path).convert("RGB")
        
        # Create prompt based on question type
        if improved_prompting:
            prompt = self._create_improved_prompt(question)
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
        
        # Decode and clean answer
        answer = self.processor.decode(output[0], skip_special_tokens=True)
        answer = answer.split("ASSISTANT:")[-1].strip()
        
        # Clean up answer if using improved prompting
        if improved_prompting:
            answer = answer.split()[0].rstrip('.,!?#')
        
        return answer
    
    def _create_improved_prompt(self, question: str) -> str:
        """
        Create task-specific prompt for better accuracy.
        
        Args:
            question: Original question
            
        Returns:
            Improved prompt string
        """
        question_lower = question.lower()
        
        if "how many" in question_lower:
            return f"USER: <image>\n{question} Answer with just a number.\nASSISTANT:"
        elif "is there" in question_lower or "is the" in question_lower:
            return f"USER: <image>\n{question} Answer with just yes or no.\nASSISTANT:"
        elif "what environment" in question_lower:
            return f"USER: <image>\n{question} Answer with one word: urban or rural.\nASSISTANT:"
        else:
            return f"USER: <image>\n{question} Answer concisely.\nASSISTANT:"
