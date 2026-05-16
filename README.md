# Fine-Tuning Gemma-2B for Customer Support Q&A

This repository contains an end-to-end pipeline for fine-tuning the `google/gemma-2-2b-it` (Gemma-2B Instruction Tuned) large language model to act as a highly specialized and professional customer support chatbot. 

## Project Objective

The goal of this assignment is to train and evaluate a quantized, low-rank adaptation (QLoRA) of the Gemma-2B model. We aim to measure the model's performance improvement on customer support tasks, comparing its base configuration, prompt-engineered (few-shot) behavior, and its task-adapted fine-tuned version.

## Key Pipeline Components

1. **Environment Setup & Dependencies**: PEFT (`peft==0.13.2`), `transformers==4.46.0`, `trl==0.12.1`, `bitsandbytes`, and optimization libraries for efficient memory usage.
2. **Dataset Processing**: Loaded from `bitext/Bitext-customer-support-llm-chatbot-training-dataset`, formatting a subset of instructions and intents into specific `<bos><start_of_turn>...` conversation structures.
3. **Quantization & Base Model Setup**: The model is loaded in 4-bit precision utilizing `BitsAndBytesConfig` (NormalFloat4 / Double Quantization) to fit within a ~15GB consumer GPU (NVIDIA T4).
4. **Adapter Initialization (LoRA)**: Initializing PEFT adaptors (`TaskType.CAUSAL_LM`) injected into the Gemma blocks.
5. **Training (SFTTrainer)**: Running Supervised Fine-Tuning over 1000 examples across 3 epochs.
6. **Inference & Metrics**: Generating qualitative answers along with ROUGE-1, ROUGE-2, ROUGE-L, and BLEU comparisons against unseen evaluation queries.

## Hardware & Training Configuration

* **GPU**: NVIDIA T4 (15GB VRAM)
* **Training Examples**: 1,000 (stratified by intent)
* **Test Examples**: 50
* **Max Sequence Length**: 512 tokens
* **Epochs**: 3
* **Batch Size**: 2 (with gradient accumulation reaching effective size of 8)
* **Learning Rate**: 2e-4 (using cosine decay)
* **Optimizer**: `paged_adamw_32bit`
* **Quantization**: NF4 (4-bit datatype), compute type `torch.float16`

## Proper Findings & Results

**Loss Tracking**
- **Initial Loss**: 3.1544
- **Final Loss**: 0.3927

**Model Evaluation & Comparison**
Through empirical text generation comparisons and token overlap evaluation (ROUGE / BLEU):
1. **Base Model (`gemma-2-2b-it`)**: Often overly verbose, failing to adopt the strict persona boundaries dictated by the prompt natively without digressions.
2. **Prompt-Engineered Model (Few-Shot Baseline)**: Improved significantly by adopting the empathetic style, but at a high cost of context window limits and redundant input tokens constraint.
3. **Fine-Tuned Model (PEFT/QLoRA)**: Directly mapped the specific syntax and semantic style of a professional e-commerce agent. The model generated crisp, directly actionable guidance (e.g., specific instructions for updating addresses, canceling orders, and tracking packages) maintaining the tone inherently, reducing hallucinations, and scoring substantially higher across ROUGE and BLEU against ground truth answers.

## Artifacts included

* `Assignment_2.ipynb`: The main notebook containing the data-preprocessing, parameter setup, metrics evaluation, and interactive IPyWidget UI demo.
