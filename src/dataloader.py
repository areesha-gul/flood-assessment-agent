"""
FloodVQA DataLoader for AIFloodSense dataset.
"""

import pandas as pd
from pathlib import Path
from typing import List, Dict


class FloodVQADataLoader:
    """Load and process AIFloodSense VQA dataset."""
    
    QUESTION_COLS = [
        "How many buildings are in the image?",
        "What environment is flooded?",
        "Is there sky present?",
        "Is the image flooded?",
        "How many buildings are flooded?"
    ]
    
    def __init__(self, data_dir: str, split: str = "train"):
        """
        Initialize the dataloader.
        
        Args:
            data_dir: Path to AIFloodSense dataset directory
            split: Dataset split ('train' or 'test')
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.csv_path = self.data_dir / f"AIFloodSense-VQA-{split}.csv"
        self.image_dir = self.data_dir / split / "images"
        
        # Load CSV
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {self.csv_path}")
        
        self.df = pd.read_csv(self.csv_path)
        
        # Clean whitespace from string columns
        for col in self.df.columns:
            if pd.api.types.is_string_dtype(self.df[col]):
                self.df[col] = self.df[col].str.strip()
        
        print(f"Loaded {split} set: {len(self.df)} images")
    
    def load_vqa_samples(self) -> List[Dict[str, str]]:
        """
        Load all VQA samples as list of dicts.
        
        Returns:
            List of sample dictionaries with keys:
                - image_path: Full path to image
                - image_name: Image filename
                - question: Question text
                - answer: Ground truth answer
        """
        samples = []
        
        for idx, row in self.df.iterrows():
            img_name = row["Img Name"]
            img_path = self.image_dir / img_name
            
            for question in self.QUESTION_COLS:
                answer = str(row[question]).strip()
                samples.append({
                    "image_path": str(img_path),
                    "image_name": img_name,
                    "question": question,
                    "answer": answer
                })
        
        return samples
