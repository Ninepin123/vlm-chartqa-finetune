# Results: local-smolvlm-500m

- Model: `HuggingFaceTB/SmolVLM-500M-Instruct`
- Dataset: `HuggingFaceM4/ChartQA` (test n=1000)

## Relaxed accuracy

| Variant | Overall | Human subset | Augmented subset | n |
|---|---|---|---|---|
| base | 35.00% | 30.65% | 39.29% | 1000 |
| finetuned | 43.30% | 33.47% | 52.98% | 1000 |

Fine-tuning changed overall relaxed accuracy by **+8.30 points**.

![Accuracy comparison](accuracy_comparison.png)

## Training summary

- LoRA adapters: 224 modules, r=16, alpha=32, dropout=0.05
- Trainable parameters: 8,683,520 (1.68% of 516,165,824)
- Schedule: 1 epoch(s) (ran 500 optimizer steps), lr=0.0001 (cosine), batch=4x4
- Runtime: 3,708 s, peak GPU memory: 2.273 GiB

![Loss curve](loss_curve.png)

## Qualitative examples

![Examples](examples.png)

_Each chart title shows the question, the target answer, and both predictions; the first examples are ones the fine-tuned model fixed relative to the base model._
