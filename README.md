# Assignment 2: Neural Language Model Training (PyTorch)

This repository is my submission for the research intern assignment. The objective was to build, train, and analyze a neural language model from scratch using PyTorch and a provided text, "Pride and Prejudice".

This project successfully fulfills all core requirements, including:
1.  **From-Scratch Implementation:** Both an **LSTM** and a **Transformer** model were built from scratch (`src/model.py`).
2.  **Data Pipeline:** A robust, from-scratch data preprocessing and batching pipeline was created (`src/data_utils.py`).
3.  **Checkpoint Analysis:** The three required scenarios—**Underfitting**, **Overfitting**, and **Best Fit**—were successfully generated, and their loss plots are included in the final report.
4.  **Final Metric:** All models were evaluated using **Perplexity (PPL)**.

The most significant finding was that a **Tuned LSTM (PPL: 167.80)** outperformed a **Tuned Transformer (PPL: 173.25)** on this small dataset, but an **Ensemble** of the two achieved the best performance overall (PPL: **149.92**).

---

## Key Findings: Final Model Performance

A comprehensive hyperparameter sweep (22+ experiments) was conducted to find the optimal configuration. The full analysis is in `final_report.pdf`, but the final "unbiased" Test Perplexity scores are below:

| Model / Experiment | Parameters | Final Test PPL | Key Observation |
| :--- | :--- | :--- | :--- |
| **LSTM (Tuned)** | 8.6M | **167.80** | **Best Individual Model.** Proved superior to the Transformer. |
| **Transformer (Tuned)** | 5.7M | **173.25** | **(Extra Credit)** Outperforms baseline LSTM but is less stable. |
| **Ensemble Model** | ~14.3M | **149.92** | **OVERALL WINNER.** (Innovative Approach). |
| `lstm_underfit` | 648K | 249.69 | **(Requirement)** High PPL, proves model is too simple. |
| `lstm_overfit` | 30.3M | 243.96 | **(Requirement)** Proves overfitting (Valid PPL > 450). |

---

## Repository Structure

The project is organized into two main folders: the `dataset/` and the `src/` directory. All commands should be run from within the `src/` folder.

NLM/
- .gitignore                <-- Ignores logs, models,
- Assignment2.pdf           <-- The original assignment PDF
- final_report.pdf          <-- The final, detailed PDF report
- README.md                 <-- This file
- dataset/
  - Pride_and_Prejudice...txt   <-- The raw text corpus
- src/
  - __pycache__/          <-- (Ignored)
  - logs/                 <-- (Ignored) Contains all 22+ experiment logs
  - models/               <-- (Ignored) Contains all .pth model checkpoints
  - data_utils.py         <-- The custom "from scratch" data pipeline
  - model.py              <-- The from-scratch LSTM and Transformer models
  - train.py              <-- The main script for training all models
  - plotter.py            <-- Script to generate .png plots from logs
  - repl.py               <-- [Extra Credit] A "smart" REPL for model inference
  - ensemble_eval.py  <-- [Extra Credit] Runs the final comparison

---

## 1. Setup & Installation

The project uses `pyenv` for environment management and `pip` for packages. All code was developed and tested on Linux with an NVIDIA GPU (CUDA 12.1).

```bash
# 1. Navigate to the project's root directory
cd NLM/

# 2. Set the local Python version (installs if needed)
# (This assumes you have pyenv installed)
pyenv install 3.10.13
pyenv virtualenv 3.10.13 nlp-project
pyenv local nlp-project

# 3. Activate the environment
# (This may happen automatically. If not, use 'source .venv/bin/activate')

# 4. Install all required packages
pip install -r requirements.txt
```

---

## 2. How to Run Training & Inference

All commands must be run from inside the `src/` directory.

```bash
cd src/
```

### A. Run the "Three Fits" Experiments (Core Requirement)

These commands will re-generate the three required models and logs.

```bash
# 1. Run "Best Fit" (This is the tuned LSTM, our best individual model)
python train.py --run_name "lstm_best_fit_tuned" --data_path ../dataset --learning_rate 0.00035 --epochs 30

# 2. Run "Underfit"
python train.py --run_name "lstm_underfit" --data_path ../dataset --embed_size 32 --hidden_size 64 --num_layers 1 --epochs 10

# 3. Run "Overfit"
python train.py --run_name "lstm_overfit" --data_path ../dataset --hidden_size 1024 --num_layers 3 --dropout 0.0 --epochs 50
```

### B. Run the Transformer Experiment

This trains the best-performing Transformer model.

```bash
# 4. Run "Best Fit" Transformer
python train.py --run_name "transformer_best_fit" --data_path ../dataset --model_type "Transformer" --epochs 30 --embed_size 256 --nhead 4 --d_hid 1024 --num_layers 3 --dropout 0.1 --learning_rate 0.0005
```

### C. Run the Final Analysis

This script generates the final PPL comparison table and the step-by-step qualitative demo.

```bash
# Make sure you have trained 'lstm_more_lr_00035' and 'transformer_best_fit' first
python ensemble_eval.py
```

### D. Run the Interactive REPL (Extra Credit)

This script loads *all* trained models from the `src/models/` folder and presents a menu.

```bash
# Run the REPL
python repl.py
```
**Output:**
```
Select a model to load:
  [1] lstm_best_fit_tuned
  [2] lstm_more_lr_00035
  ...
  [6] transformer_best_fit
Enter number (1-6) or Q to quit:
```

### E. Generate Plots

To regenerate any plot from its log file:

```bash
# Example: Generate the plot for the "Overfit" model
python plotter.py --run_name "lstm_overfit"
```
This will save `lstm_overfit_loss_plot.png` in the root `NLM/` folder.

---

## Trained Models & Logs (Google Drive)

As required by the assignment, all 22+ experimental log files, all final `.png` plots, and all trained model checkpoints (`.pth` files) are archived and publicly accessible on Google Drive:

**https://drive.google.com/drive/folders/14gJRDe88B999fmO-nEH3sHnJBo3WfMsU?usp=drive_link**

---

## Extra Credit & Innovations

1.  **Improved Model Performance:** I first implemented and tuned an **LSTM** (achieving a Test PPL of **167.80**). I then implemented a **Transformer** from scratch and tuned it (Test PPL: **173.25**). This in-depth comparison proved that for this small dataset, the highly-tuned LSTM was the superior *individual* model.

2.  **Innovative Approach:** I implemented two innovative approaches:
    * **Ensemble Model:** I created `ensemble_eval.py` to combine my best LSTM and best Transformer. This hybrid model achieved a Test PPL of **149.92**, outperforming all individual models.
    * **REPL:** I created `repl.py`, an interactive script that automatically scans the `models/` directory, parses the log files to determine each model's architecture, and loads the correct one from a user-friendly menu for text generation.