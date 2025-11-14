# This script loads the two best models (LSTM and Transformer)
# and performs a final, "fair" evaluation of all three models
# on the test set. It provides both a quantitative (PPL)
# and qualitative (step-by-step prediction) analysis.

import torch
import torch.nn as nn
import argparse
import time
import os
import re
import ast  
import math
import logging

# Import custom files
import data_utils
from model import LSTMLanguageModel, TransformerLanguageModel

def setup_logger():
    """Sets up a dedicated logger for this script."""
    logger = logging.getLogger('Ensemble')
    logger.setLevel(logging.INFO)
    
    if logger.hasHandlers():
        logger.handlers.clear()
        
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter('%(message)s'))
    
    logger.addHandler(console_handler) 
    logger.propagate = False
    return logger

def find_log_for_model(run_name, log_dir='logs'):
    """Finds the most recent log file that matches a given run_name."""
    if not os.path.exists(log_dir):
        return None
    matching_logs = []
    for fname in os.listdir(log_dir):
        if fname.startswith(run_name) and fname.endswith('.log'):
            matching_logs.append(fname)
    if not matching_logs:
        return None
    return os.path.join(log_dir, sorted(matching_logs)[-1])

def parse_args_from_log(log_path):
    """Parses a log file and extracts the model's architecture arguments."""
    arg_regex = re.compile(r"Arguments: ({.*?})")
    with open(log_path, 'r') as f:
        log_content = f.read()
    match = arg_regex.search(log_content)
    if not match:
        raise ValueError(f"Could not find arguments in log file: {log_path}")
    arg_dict = ast.literal_eval(match.group(1))
    return argparse.Namespace(**arg_dict)

def load_model_from_run(run_name, vocab_size, device):
    """
    Finds the log, parses the args, and loads the correct
    model architecture and weights.
    """
    log_path = find_log_for_model(run_name)
    if not log_path:
        raise FileNotFoundError(f"No log file found for '{run_name}' in 'logs/'")
    
    args = parse_args_from_log(log_path)
    
    model_path = os.path.join('models', f"{run_name}.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")
        
    if args.model_type == 'LSTM':
        model = LSTMLanguageModel(vocab_size, args.embed_size, args.hidden_size, args.num_layers, 0.0).to(device)
    elif args.model_type == 'Transformer':
        model = TransformerLanguageModel(vocab_size, args.embed_size, args.nhead, args.d_hid, args.num_layers, 0.0).to(device)
    else:
        raise ValueError(f"Unknown model type in log: {args.model_type}")
            
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    
    return model, args.model_type

# --- 3. Evaluation Function (Quantitative) ---

def evaluate(model, model_type, data, criterion, seq_len, batch_size, device):
    """Runs a single model on the test set."""
    model.eval()
    
    if model_type == 'LSTM':
        hidden = model.init_hidden(batch_size, device)
    
    total_loss = 0.0
    
    with torch.no_grad():
        for i in range(0, data.size(0) - 1, seq_len):
            inputs, targets = data_utils.get_batch(data, i, seq_len)
            
            if model_type == 'LSTM':
                logits, hidden = model(inputs, hidden)
                hidden = (hidden[0].detach(), hidden[1].detach())
            else:
                logits, _ = model(inputs)
            
            loss = criterion(logits, targets)
            total_loss += loss.item()
            
    # Use the actual number of batches for a precise average
    return total_loss / (len(data) // seq_len)

def evaluate_ensemble(lstm_model, tf_model, data, criterion, seq_len, batch_size, device):
    """Runs the ensemble on the test set."""
    lstm_model.eval()
    tf_model.eval()
    
    lstm_hidden = lstm_model.init_hidden(batch_size, device)
    total_loss = 0.0
    
    with torch.no_grad():
        for i in range(0, data.size(0) - 1, seq_len):
            inputs, targets = data_utils.get_batch(data, i, seq_len)
            
            lstm_logits, lstm_hidden = lstm_model(inputs, lstm_hidden)
            lstm_hidden = (lstm_hidden[0].detach(), lstm_hidden[1].detach())
            
            tf_logits, _ = tf_model(inputs)
            
            ensemble_logits = (lstm_logits + tf_logits) / 2.0
            
            loss = criterion(ensemble_logits, targets)
            total_loss += loss.item()
            
    return total_loss / (len(data) // seq_len)

def ensemble_difference(lstm_model, tf_model, corpus, test_data, device, k=3, start_index=500, num_steps=5):
    """
    Runs a single sequence from the test set through all models
    to show the difference in their top-k predictions.
    """
    logger = logging.getLogger('Ensemble')
    logger.info("\n" + "=" * 70)
    logger.info(f"| Qualitative Analysis: Predicting {num_steps} words step-by-step")
    logger.info("=" * 70)
    
    lstm_model.eval()
    tf_model.eval()
    
    test_data_batch1 = test_data[:, 0].unsqueeze(1) # Shape [test_len, 1]
    
    prompt_len = 15
    prompt_ids = test_data_batch1[start_index : start_index + prompt_len]
    
    prompt_text = " ".join([corpus.vocab.idx_to_word[id.item()] for id in prompt_ids])
    logger.info(f"PROMPT: '{prompt_text} ...'")
    
    # Initialize states
    lstm_hidden = lstm_model.init_hidden(1, device)
    _, lstm_hidden = lstm_model(prompt_ids, lstm_hidden)
    
    tf_input = prompt_ids
    
    current_word_id = prompt_ids[-1, :].unsqueeze(0)
    
    def get_top_k_with_probs(logits, k):
        """Helper to get top k predictions with their probabilities"""
        # We apply softmax to the *logits* to get probabilities
        probs = torch.softmax(logits, dim=-1)
        top_probs, top_indices = torch.topk(probs, k)
        return [(corpus.vocab.idx_to_word[idx.item()], prob.item() * 100) for idx, prob in zip(top_indices, top_probs)]

    def get_prob_for_word(logits, target_word_id):
        """Helper to get the probability of a *specific* word"""
        probs = torch.softmax(logits, dim=-1)
        return probs[target_word_id].item() * 100

    with torch.no_grad():
        for i in range(num_steps):
            # Get Ground Truth Word
            actual_next_id = test_data_batch1[start_index + prompt_len + i].item()
            actual_next_word = corpus.vocab.idx_to_word[actual_next_id]
            
            # Get Predictions for all 3 models
            lstm_input = current_word_id
            lstm_logits, lstm_hidden = lstm_model(lstm_input, lstm_hidden)
            lstm_logits_1d = lstm_logits.squeeze(0) # Shape [vocab_size]
            
            tf_logits_all_steps, _ = tf_model(tf_input)
            tf_logits_1d = tf_logits_all_steps.view(-1, vocab_size)[-1, :] # Shape [vocab_size]

            ensemble_logits_1d = (lstm_logits_1d + tf_logits_1d) / 2.0
            
            lstm_top_preds = get_top_k_with_probs(lstm_logits_1d, k)
            tf_top_preds = get_top_k_with_probs(tf_logits_1d, k)
            ensemble_top_preds = get_top_k_with_probs(ensemble_logits_1d, k)

            lstm_prob_correct = get_prob_for_word(lstm_logits_1d, actual_next_id)
            tf_prob_correct = get_prob_for_word(tf_logits_1d, actual_next_id)
            ensemble_prob_correct = get_prob_for_word(ensemble_logits_1d, actual_next_id)

            logger.info("\n" + "-" * 70)
            logger.info(f"STEP {i+1}: Input Word: '{corpus.vocab.idx_to_word[current_word_id.item()]}'  |  GROUND TRUTH: '{actual_next_word}'")
            logger.info(f"| {'Model':<12} | {'Top 3 Predictions (Word, Probability)':<55} | Prob. of '{actual_next_word}' |")
            logger.info(f"|{'-'*12:s}|{'-'*55:s}|{'-'*18:s}|")
            
            lstm_preds_str = ", ".join([f"{w} ({p:.1f}%)" for w, p in lstm_top_preds])
            logger.info(f"| {'LSTM':<12} | {lstm_preds_str:<55} | {lstm_prob_correct:17.2f}% |")
            
            tf_preds_str = ", ".join([f"{w} ({p:.1f}%)" for w, p in tf_top_preds])
            logger.info(f"| {'Transformer':<12} | {tf_preds_str:<55} | {tf_prob_correct:17.2f}% |")
            
            ensemble_preds_str = ", ".join([f"{w} ({p:.1f}%)" for w, p in ensemble_top_preds])
            logger.info(f"| {'Ensemble':<12} | {ensemble_preds_str:<55} | {ensemble_prob_correct:17.2f}% |")

            current_word_id = test_data_batch1[start_index + prompt_len + i].unsqueeze(0)
            tf_input = test_data_batch1[start_index : start_index + prompt_len + i + 1]

    logger.info("=" * 70)

if __name__ == '__main__':
    logger = setup_logger()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"--- Running Final Ensemble Evaluation ---")
    logger.info(f"Using device: {device}")
    
    LSTM_RUN_NAME = 'lstm_more_lr_00035'
    TF_RUN_NAME = 'transformer_best_fit'
    
    EVAL_BATCH_SIZE = 16
    SEQ_LEN = 35

    logger.info("Loading corpus from ../dataset...")
    corpus = data_utils.Corpus('../dataset')
    vocab_size = len(corpus.vocab)
    logger.info(f"Corpus loaded (Vocab size: {vocab_size}).")
    
    test_data = data_utils.create_batches(corpus.test_ids, EVAL_BATCH_SIZE, device)

    try:
        logger.info(f"Loading LSTM model: {LSTM_RUN_NAME}...")
        lstm_model, lstm_model_type = load_model_from_run(LSTM_RUN_NAME, vocab_size, device)
        
        logger.info(f"Loading Transformer model: {TF_RUN_NAME}...")
        tf_model, tf_model_type = load_model_from_run(TF_RUN_NAME, vocab_size, device)
        
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        logger.error(f"Please make sure you have successfully trained both '{LSTM_RUN_NAME}' and '{TF_RUN_NAME}' first.")
        exit()

    logger.info("Models loaded. Re-calculating all PPL scores for a fair comparison...")
    criterion = nn.CrossEntropyLoss()
    
    # Evaluate LSTM
    lstm_loss = evaluate(lstm_model, lstm_model_type, test_data, criterion, SEQ_LEN, EVAL_BATCH_SIZE, device)
    lstm_ppl = math.exp(lstm_loss)
    
    # Evaluate Transformer
    tf_loss = evaluate(tf_model, tf_model_type, test_data, criterion, SEQ_LEN, EVAL_BATCH_SIZE, device)
    tf_ppl = math.exp(tf_loss)
    
    # Evaluate Ensemble
    ensemble_loss = evaluate_ensemble(
        lstm_model, tf_model, test_data, 
        criterion, SEQ_LEN, EVAL_BATCH_SIZE, device
    )
    ensemble_ppl = math.exp(ensemble_loss)
    
    logger.info("\n" + "=" * 70)
    logger.info(f"| Final Quantitative Analysis (Test Set)")
    logger.info("=" * 70)
    logger.info(f"| Model                   | Test Loss | Test PPL |")
    logger.info(f"|-------------------------|-----------|----------|")
    logger.info(f"| LSTM ('{LSTM_RUN_NAME}')  | {lstm_loss:9.2f} | {lstm_ppl:8.2f} |")
    logger.info(f"| Transformer ('{TF_RUN_NAME}') | {tf_loss:9.2f} | {tf_ppl:8.2f} |")
    logger.info(f"| Ensemble (LSTM + TF)    | {ensemble_loss:9.2f} | {ensemble_ppl:8.2f} |")
    logger.info("=" * 70)

    ensemble_difference(
        lstm_model, tf_model, corpus, 
        test_data, 
        device, 
        k=3, 
        start_index=500, # Pick an arbitrary spot in the test set
        num_steps=5
    )