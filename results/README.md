# Baseline Results

Results from running LLaVA-1.5-7B on AIFloodSense VQA test set.

## Files

- `baseline_summary.txt` - accuracy summary by question type
- `baseline_results.csv` - all predictions with ground truth
- `predictions_sample.png` - sample images with predictions

## Summary

Model: LLaVA-1.5-7B (4-bit quantized)  
Dataset: AIFloodSense VQA test  
Samples: 10 (seed=42)

**Overall: 50% accuracy (5/10 correct)**

### By question type

| Question | Accuracy |
|----------|----------|
| Is the image flooded? | 100% (3/3) |
| What environment is flooded? | 50% (1/2) |
| Is there sky present? | 50% (1/2) |
| How many buildings? | 0% (0/2) |
| How many flooded buildings? | 0% (0/1) |

### Notes

The model handles binary yes/no questions well but struggles with counting. Environment classification is hit or miss.
