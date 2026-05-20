# Gemma 4 E2B Healthcare Fine-Tuning

Fine-tuning **Gemma 4 E2B** on a healthcare question-answering dataset using Hugging Face Transformers, TRL, and PyTorch.

This project focuses on:

* Domain-specific LLM fine-tuning
* Training stability optimization
* Hyperparameter experimentation
* TensorBoard-based training analysis

---

# Project Overview

The objective of this project was to fine-tune Gemma 4 E2B on curated medical Q&A data and analyze how different hyperparameter configurations affect:

* Training loss convergence
* Gradient stability
* Learning rate scheduling
* Overall optimization behavior

The project compares two different training runs and demonstrates how relatively small optimization changes can significantly improve training stability.

---

# Tech Stack

* Python
* PyTorch
* Hugging Face Transformers
* TRL (SFTTrainer)
* TensorBoard
* Gemma 4 E2B

---

# Dataset

Medical Q&A data was generated using:

```python
dataset = load_dataset(
    "medalpaca/medical_meadow_medical_flashcards",
    split="train"
)
```

The dataset was formatted into the Gemma chat template structure before training.

Example format:

```text
<|turn>user
What causes hypertension? <turn|>

<|turn>model
Hypertension can be caused by... <turn|>
```

---

# Training Configurations

## Run 1 — Baseline Configuration

```python
args = SFTConfig(
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 4,
    max_steps = 300,
    learning_rate = 2e-4,
    logging_steps = 1,
    logging_strategy = "steps",
    report_to = "tensorboard",
    save_strategy = "steps",
    save_steps = 25,
    eval_strategy = "no",
    output_dir = "./results",
)
```

### Observations

* Faster but noisier training
* Higher gradient spikes
* Less stable convergence
* More fluctuation in loss curves

---

## Run 2 — Optimized Configuration

```python
args = SFTConfig(
    per_device_train_batch_size = 2,
    gradient_accumulation_steps = 4,
    num_train_epochs = 5,

    learning_rate = 1e-4,
    lr_scheduler_type = "cosine",
    warmup_ratio = 0.05,

    max_grad_norm = 1.0,

    fp16 = not torch.cuda.is_bf16_supported(),
    bf16 = torch.cuda.is_bf16_supported(),

    logging_steps = 10,
    logging_strategy = "steps",
    report_to = "tensorboard",

    save_strategy = "epoch",
    save_total_limit = 3,

    eval_strategy = "no",

    output_dir = "./results",
    seed = 3407,
)
```

### Improvements

* Smoother training loss decay
* Stable gradient norms
* Better learning rate scheduling
* More stable optimization overall

---

# Training Results

## Key Findings

### Loss Convergence

The optimized run achieved significantly smoother and more stable convergence compared to the baseline configuration.

### Gradient Stability

Adding:

* gradient clipping
* warmup
* lower learning rate

greatly reduced gradient spikes during training.

### Scheduler Impact

The cosine learning rate scheduler produced a smoother decay curve and improved optimization stability.

---

# TensorBoard Monitoring

Training metrics tracked:

* `train/loss`
* `train/learning_rate`
* `train/grad_norm`

Launch TensorBoard:

```bash
tensorboard --logdir runs
```

---

# Project Structure

```text
.
├── datagen.py
├── train.py
├── results/
├── runs/
├── gemma4_e2b_healthcare.json
└── README.md
```

---

# Installation

```bash
pip install torch transformers datasets trl accelerate tensorboard
```

---

# Running Training

```bash
python train.py
```

---

# Future Improvements

* Add validation/evaluation pipeline
* Experiment with QLoRA
* Integrate Retrieval-Augmented Generation (RAG)
* Train on larger medical datasets
* Deploy as an interactive healthcare assistant

---

# Key Takeaway

One of the most important lessons from this project:

> Training stability is often as important as model architecture during LLM fine-tuning.

Careful tuning of:

* learning rate
* scheduler
* warmup
* gradient clipping
* effective batch size

can dramatically improve convergence quality and model behavior.

---

# Author

Yash Pathak
