# Flood Assessment Agent

VQA system for analyzing flood images using LLaVA vision-language models.

## Overview

This project uses the LLaVA-1.5-7B model to answer questions about flood images from the AIFloodSense dataset. It can:

- Count flooded buildings
- Classify flood environments (urban/rural)
- Detect sky presence
- Identify if images show flooding
- Count buildings in scenes

## Features

- Modular code structure separating data loading, inference, and evaluation
- 4-bit quantization to run on limited GPU resources
- Task-specific prompting for better accuracy
- Detailed accuracy metrics by question type

## Project Structure

```
flood-assessment-agent/
├── src/
│   ├── __init__.py
│   ├── dataloader.py         # dataset loader
│   ├── model.py              # model wrapper
│   └── evaluation.py         # evaluation utilities
├── notebooks/
│   └── aifloodsenses.ipynb   # main notebook
├── results/
│   ├── baseline_results.csv
│   ├── baseline_summary.txt
│   ├── predictions_sample.png
│   └── README.md
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### Local Setup

```bash
git clone https://github.com/yourusername/flood-assessment-agent.git
cd flood-assessment-agent

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### GPU Setup

This needs a GPU to run. I use Kaggle notebooks with GPU enabled (Settings → Accelerator → GPU T4 x2).
Google Colab works too (Runtime → Change runtime type → GPU).

## Usage

### Python modules

```python
from src.dataloader import FloodVQADataLoader
from src.model import FloodVQAModel
from src.evaluation import VQAEvaluator

loader = FloodVQADataLoader(data_dir="/path/to/AIFloodSense", split="test")
samples = loader.load_vqa_samples()

model = FloodVQAModel(model_id="llava-hf/llava-1.5-7b-hf", use_4bit=True)

answer = model.answer_question(
    image_path="path/to/image.jpg",
    question="Is the image flooded?"
)

evaluator = VQAEvaluator(model)
results, accuracy = evaluator.evaluate(samples=samples, num_samples=10)
```

### Jupyter notebook

Open `notebooks/aifloodsenses.ipynb` on Kaggle or Colab and run the cells.

## Performance

Baseline results with LLaVA-1.5-7B:

| Question Type | Accuracy |
|--------------|----------|
| Is the image flooded? | 100% |
| What environment is flooded? | 50% |
| Is there sky present? | 50% |
| How many buildings are in the image? | 0% |
| How many buildings are flooded? | 0% |

Overall: 50% (10 samples tested)

More details in the [`results/`](results/) folder.

## Dataset

Using [AIFloodSense VQA dataset](https://www.kaggle.com/datasets/areeshagul12/aiflood).

```
AIFloodSense/
├── train/images/
├── test/images/
├── AIFloodSense-VQA-train.csv
└── AIFloodSense-VQA-test.csv
```

## License

MIT

## Acknowledgments

Thanks to the AIFloodSense dataset creators and the LLaVA team.