# src/train.py
# Main script to run training and evaluation.

import os
import time
import math
import logging
import argparse
import torch
import torch.nn as nn
from torch.optim import Adam

# Import custom files
import data_utils
from model import LSTMLanguageModel, TransformerLanguageModel

def setup_logging(args):
    """Creates a 'src/logs' directory and a logger."""
    
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    log_filename = f"{args.run_name}_{timestamp}.log"
    
    # Create the 'src/logs' directory if it doesn't already exist
    # os.path.dirname(__file__) gets the directory of the current script (src)
    log_dir = os.path.join(os.path.dirname(__file__), 'logs')
    os.makedirs(log_dir, exist_ok=True)
    
    log_filepath = os.path.join(log_dir, log_filename)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # Clear any existing handlers to avoid duplicate logs
    if logger.hasHandlers():
        logger.handlers.clear()
    
    # 1. File Handler
    file_handler = logging.FileHandler(log_filepath)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)
    
    # 2. Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter('%(message)s')) # Simpler format
    logger.addHandler(console_handler)
    
    return logger

def main(args):
    """
    Main function to load data, build the model,
    and run the training and evaluation loop.
    """
    
    overall_start_time = time.time() # Start overall timer
    
    logger = setup_logging(args)
    logger.info(f"Starting run: {args.run_name}")
    logger.info(f"Arguments: {vars(args)}")
    
    torch.manual_seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Load Data
    logger.info("Loading and preprocessing corpus...")
    data_start_time = time.time()
    
    corpus = data_utils.Corpus(args.data_path)
    vocab_size = len(corpus.vocab)
    
    logger.info(f"Corpus loaded in {time.time() - data_start_time:.2f}s")
    logger.info(f"Vocabulary size: {vocab_size}")

    logger.info("Creating train/validation/test batches...")
    train_data = data_utils.create_batches(corpus.train_ids, args.batch_size, device)
    valid_data = data_utils.create_batches(corpus.valid_ids, args.eval_batch_size, device)
    test_data = data_utils.create_batches(corpus.test_ids, args.eval_batch_size, device)

    # Build the Model
    logger.info(f"Building {args.model_type} model...")
    model_start_time = time.time()
    
    if args.model_type == 'LSTM':
        model = LSTMLanguageModel(
            vocab_size=vocab_size,
            embed_size=args.embed_size,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout
        ).to(device)
    elif args.model_type == 'Transformer':
        model = TransformerLanguageModel(
            vocab_size=vocab_size,
            embed_size=args.embed_size,
            num_heads=args.nhead,
            hidden_size=args.d_hid,
            num_layers=args.num_layers,
            dropout=args.dropout
        ).to(device)
    else:
        raise ValueError("Invalid model type. Choose 'LSTM' or 'Transformer'.")
        
    logger.info(f"Model built in {time.time() - model_start_time:.2f}s")
    
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total trainable model parameters: {total_params:,}")

    # Define Loss Function and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=args.learning_rate)

    # Run the Training and Evaluation Loop
    logger.info("--- Starting Training ---")
    best_val_loss = float('inf') 
    
    # Define the unique path for this model's checkpoint
    model_dir = os.path.join(os.path.dirname(__file__), 'models')
    os.makedirs(model_dir, exist_ok=True)
    best_model_path = os.path.join(model_dir, f"{args.run_name}.pth")

    for epoch in range(1, args.epochs + 1):
        epoch_start_time = time.time()
        
        # Training Phase
        train_start_time = time.time()
        train_loss = train_one_epoch(model, train_data, criterion, optimizer, args.seq_len, args.batch_size, args.clip_grad, device, args.model_type)
        train_time = time.time() - train_start_time
        
        # Validation Phase
        eval_start_time = time.time()
        val_loss = evaluate(model, valid_data, criterion, args.seq_len, args.eval_batch_size, device, args.model_type)
        eval_time = time.time() - eval_start_time
        
        val_perplexity = math.exp(val_loss)
        epoch_time = time.time() - epoch_start_time
        
        logger.info(f"| Epoch {epoch:3d} / {args.epochs:3d} | Epoch Time: {epoch_time:5.2f}s | "
                    f"Train Time: {train_time:5.2f}s | Eval Time: {eval_time:5.2f}s |")
        logger.info(f"|           | Train Loss: {train_loss:5.2f} | "
                    f"Valid Loss: {val_loss:5.2f} | Valid PPL: {val_perplexity:8.2f} |")
        
        # Save the "Best Fit" model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            logger.info(f"|           | New best model found! Saving to {best_model_path}")
            
    # Final Test (after all epochs)
    logger.info("--- Training Finished ---")
    logger.info(f"Loading best model from {best_model_path} and running on test set...")
    
    load_start_time = time.time()
    # Re-create the empty model shell
    if args.model_type == 'LSTM':
        best_model = LSTMLanguageModel(
            vocab_size=vocab_size,
            embed_size=args.embed_size,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout
        ).to(device)
    elif args.model_type == 'Transformer':
        best_model = TransformerLanguageModel(
            vocab_size=vocab_size,
            embed_size=args.embed_size,
            num_heads=args.nhead,
            hidden_size=args.d_hid,
            num_layers=args.num_layers,
            dropout=args.dropout
        ).to(device)
    best_model.load_state_dict(torch.load(best_model_path, weights_only=True))
    logger.info(f"Best model loaded in {time.time() - load_start_time:.2f}s")
    
    # Run the model on the unseen test data
    test_start_time = time.time()
    test_loss = evaluate(best_model, test_data, criterion, args.seq_len, args.eval_batch_size, device, args.model_type)
    test_perplexity = math.exp(test_loss)
    test_time = time.time() - test_start_time
    
    logger.info("=" * 70)
    logger.info(f"| End of training | Test Time: {test_time:.2f}s | "
                f"Test Loss: {test_loss:5.2f} | Test PPL: {test_perplexity:8.2f} |")
    logger.info("=" * 70)
    
    total_run_time = time.time() - overall_start_time
    logger.info(f"Total run finished in {total_run_time / 60:.2f} minutes.")


def train_one_epoch(model, train_data, criterion, optimizer, seq_len, batch_size, clip_grad, device, model_type):
    """Runs a single epoch of training."""
    
    model.train() 
    if model_type == 'LSTM':
        hidden = model.init_hidden(batch_size, device)
    else:
        hidden = None
    total_loss = 0.0
    
    for i in range(0, train_data.size(0) - 1, seq_len):
        inputs, targets = data_utils.get_batch(train_data, i, seq_len)
        
        optimizer.zero_grad()
        if hidden is not None:
            hidden = (hidden[0].detach(), hidden[1].detach())
        
        outputs, hidden = model(inputs, hidden)
        
        loss = criterion(outputs, targets)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / (len(train_data) // seq_len)

def evaluate(model, data, criterion, seq_len, batch_size, device, model_type):
    """Runs the model on the validation or test set."""
    
    model.eval()
    if model_type == 'LSTM':
        hidden = model.init_hidden(batch_size, device)
    else:
        hidden = None
    total_loss = 0.0
    
    with torch.no_grad():
        for i in range(0, data.size(0) - 1, seq_len):
            inputs, targets = data_utils.get_batch(data, i, seq_len)
            outputs, hidden = model(inputs, hidden)
            total_loss += criterion(outputs, targets).item()
            
    return total_loss / (len(data) // seq_len)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a Language Model from scratch')
    
    parser.add_argument('--run_name', type=str, default='lstm_default_run',
                        help='A unique name for this training run (e.g., "lstm_best_fit")')
    parser.add_argument('--data_path', type=str, default='../dataset',
                        help='Path to the dataset folder (relative to the project root)')
    parser.add_argument('--model_type', type=str, default='LSTM',
                        help='Type of model to train (LSTM or Transformer)')
    parser.add_argument('--embed_size', type=int, default=256,
                        help='Size of word embeddings')
    parser.add_argument('--hidden_size', type=int, default=512,
                        help='Number of hidden units in the LSTM/Transformer')
    parser.add_argument('--num_layers', type=int, default=2,
                        help='Number of model layers')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of full passes over the training data')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--seq_len', type=int, default=35,
                        help='Sequence length for training')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate for the optimizer')
    parser.add_argument('--dropout', type=float, default=0.2,
                        help='Dropout rate (for overfitting prevention)')
    parser.add_argument('--clip_grad', type=float, default=0.5,
                        help='Gradient clipping value to prevent exploding gradients')
    parser.add_argument('--seed', type=int, default=1111,
                        help='Random seed for reproducibility')
    parser.add_argument('--nhead', type=int, default=4,
                    help='Number of attention heads (for Transformer)')
    parser.add_argument('--d_hid', type=int, default=1024,
                    help='Dimension of the feedforward layer (for Transformer)')
    parser.add_argument('--eval_batch_size', type=int, default=16,
                        help='Batch size for validation/testing')
    
    args = parser.parse_args()

    main(args)