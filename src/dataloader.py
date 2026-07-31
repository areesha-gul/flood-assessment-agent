"""
FloodVQA DataLoader for AIFloodSense dataset.
"""

import pandas as pd
from pathlib import Path
from typing import List, Dict
from collections import Counter


class FloodVQADataLoader:
    """Load and process AIFloodSense VQA dataset."""
    
    QUESTION_COLS = [
        "How many buildings are in the image?",
        "What environment is flooded?",
        "Is there sky present?",
        "Is the image flooded?",
        "How many buildings are flooded?"
    ]
    
    # Question type classification for prompt routing
    QUESTION_TYPES = {
        "How many buildings are in the image?": "count",
        "What environment is flooded?": "environment",
        "Is there sky present?": "yesno",
        "Is the image flooded?": "yesno",
        "How many buildings are flooded?": "count"
    }
    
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
        Load all VQA samples as list of dicts with question type.
        
        Returns:
            List of sample dictionaries with keys:
                - image_path: Full path to image
                - image_name: Image filename
                - question: Question text
                - question_type: Type of question (count, yesno, environment)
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
                    "question_type": self.QUESTION_TYPES[question],
                    "answer": answer
                })
        
        return samples
    
    def print_stats(self, samples: List[Dict]) -> None:
        """Print dataset statistics and answer distributions."""
        print(f"\n{'='*55}")
        print(f"DATASET STATISTICS — {self.split.upper()} SPLIT")
        print(f"{'='*55}")
        print(f"Total images   : {len(self.df)}")
        print(f"Total Q&A pairs: {len(samples)}")
        print(f"Questions/image: {len(self.QUESTION_COLS)}")
        
        print(f"\nAnswer distributions:")
        for q in self.QUESTION_COLS:
            q_samples = [s for s in samples if s['question'] == q]
            answers = [s['answer'] for s in q_samples]
            dist = Counter(answers).most_common(5)
            print(f"\n  {q}")
            for val, count in dist:
                print(f"    '{val}': {count}")
