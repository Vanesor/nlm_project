# src/repl.py
# An interactive, REPL (Read-Evaluate-Print Loop) for
# generating text from any trained model in the 'models' folder.

import torch
import torch.nn as nn
import argparse
import time
import os
import re
import ast
import logging

# Import custom files
import data_utils
from model import LSTMLanguageModel, TransformerLanguageModel

def setup_repl_logger():
    """Sets up a dedicated logger for the REPL session."""
    log_dir = os.path.join(os.path.dirname(__file__), 'logs')
    os.makedirs(log_dir, exist_ok=True)
    
    log_filepath = os.path.join(log_dir, 'repl_session.log')

    logger = logging.getLogger('REPL')
    logger.setLevel(logging.INFO)
    logger.propagate = False 
    
    if logger.hasHandlers():
        logger.handlers.clear()

    file_handler = logging.FileHandler(log_filepath)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
    logger.addHandler(file_handler)
    
    return logger

def find_available_models(model_dir='models'):
    """Scans the model directory and returns a list of .pth files."""
    if not os.path.exists(model_dir):
        return []
    models = [f.replace('.pth', '') for f in os.listdir(model_dir) if f.endswith('.pth')]
    return sorted(models)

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
    
    # Return the most recent log file
    return os.path.join(log_dir, sorted(matching_logs)[-1])

def parse_args_from_log(log_path):
    """
    Parses a log file and extracts the model's architecture arguments.
    """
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
        
    print(f"Found log file: {os.path.basename(log_path)}")
    
    args = parse_args_from_log(log_path)
    print(f"Successfully parsed args. Model type: {args.model_type}")

    model_path = os.path.join('models', f"{run_name}.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")
        
    if args.model_type == 'LSTM':
        model = LSTMLanguageModel(
            vocab_size=vocab_size,
            embed_size=args.embed_size,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=0.0
        ).to(device)
    elif args.model_type == 'Transformer':
        model = TransformerLanguageModel(
            vocab_size=vocab_size,
            embed_size=args.embed_size,
            num_heads=args.nhead,
            hidden_size=args.d_hid,
            num_layers=args.num_layers,
            dropout=0.0
        ).to(device)
    else:
        raise ValueError(f"Unknown model type in log: {args.model_type}")
            
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    
    return model, args
    

def generate_text(model, model_type, vocab, device, prompt_words, n_words, temperature):
    """
    Generates text from a given model and prompt.
    Returns the generated text as a string.
    """
    model.eval()
    generated_words = []

    try:
        input_ids = torch.tensor(
            [vocab.word_to_idx[word] for word in prompt_words], 
            dtype=torch.long
        ).to(device)
        input_ids = input_ids.unsqueeze(1)
    except KeyError as e:
        error_msg = f"\nError: The word '{e.args[0]}' is not in the vocabulary. Please try another prompt."
        print(error_msg)
        return error_msg

    hidden = None
    if model_type == 'LSTM':
        hidden = model.init_hidden(batch_size=1, device=device)
        _, hidden = model(input_ids, hidden)
        current_word_id_tensor = input_ids[-1, :].unsqueeze(0)
    else:
        current_word_id_tensor = input_ids 

    with torch.no_grad():
        for i in range(n_words):
            if model_type == 'LSTM':
                output_logits, hidden = model(current_word_id_tensor, hidden)
                word_logits = output_logits.squeeze(0) / temperature
            else: 
                output_logits, _ = model(current_word_id_tensor)
                word_logits = output_logits.view(-1, len(vocab))[-1, :] / temperature
            
            word_probs = torch.softmax(word_logits, dim=-1)
            next_word_id = torch.multinomial(word_probs, num_samples=1).item()
            new_word = vocab.idx_to_word[next_word_id]
            
            generated_words.append(new_word)
            
            next_word_id_tensor = torch.tensor([[next_word_id]], dtype=torch.long).to(device)
            if model_type == 'LSTM':
                current_word_id_tensor = next_word_id_tensor
            else:
                current_word_id_tensor = torch.cat([current_word_id_tensor, next_word_id_tensor], dim=0)

    return " ".join(generated_words)

if __name__ == '__main__':
    
    repl_logger = setup_repl_logger()
    repl_logger.info("--- REPL Session Started ---")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("Loading corpus from ../dataset...")
    try:
        corpus = data_utils.Corpus('../dataset')
        vocab_size = len(corpus.vocab)
    except FileNotFoundError:
        print("Error: Could not find dataset at ../dataset")
        print("Please make sure you are running this script from the 'src/' directory.")
        repl_logger.error("Failed to load corpus. Exiting.")
        exit()
    print(f"Corpus loaded (Vocab size: {vocab_size}).")

    while True:
        print("\n--- Model Selection Menu ---")
        available_models = find_available_models(model_dir='models')
        
        if not available_models:
            print("Error: No models found in 'src/models/'.")
            repl_logger.error("No .pth models found in src/models/. Exiting.")
            break

        for i, model_name in enumerate(available_models):
            print(f"  [{i+1}] {model_name}")
        print("  [Q] Quit")
        
        choice = input(f"Enter number (1-{len(available_models)}) or Q to quit: ")

        if choice.lower() == 'q':
            repl_logger.info("--- REPL Session Ended ---")
            break

        # Load the selected model
        try:
            choice_idx = int(choice) - 1
            if not (0 <= choice_idx < len(available_models)):
                raise ValueError()
            
            run_name = available_models[choice_idx]
            
            print(f"\nLoading model: '{run_name}'...")
            model, args = load_model_from_run(run_name, vocab_size, device)
            repl_logger.info(f"Loaded model: {run_name}")

        except Exception as e:
            print(f"Error loading model: {e}")
            repl_logger.error(f"Failed to load model {run_name}: {e}")
            continue # Go 0 to the start of the outer loop

        # Calculate parameters and print the model brief
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print("\n--- Model Architecture ---")
        print(f"  Run Name:       {run_name}")
        print(f"  Model Type:     {args.model_type}")
        print(f"  Embedding Size: {args.embed_size}")
        if args.model_type == 'LSTM':
            print(f"  Hidden Size:    {args.hidden_size}")
            print(f"  Num Layers:     {args.num_layers}")
        elif args.model_type == 'Transformer':
            print(f"  Num Layers:     {args.num_layers}")
            print(f"  Num Heads:      {args.nhead}")
            print(f"  Feedforward Dim:{args.d_hid}")
        print(f"  Dropout (Train):{args.dropout}")
        print(f"  Total Params:   {total_params:,}")
        print("----------------------------")

        print(f"\n--- Model '{run_name}' loaded. Ready to generate. ---")
        print("--- Type '0' to return to model selection. ---")

        while True:
            prompt = input("Prompt > ")
            
            if prompt.lower() == '0':
                repl_logger.info(f"Unloaded model: {run_name}")
                break # Exit the inner loop, go 0 to main menu
            
            prompt_words = prompt.lower().split()
            if not prompt_words:
                continue

            repl_logger.info(f"PROMPT: {prompt}")

            start_time = time.time()
            print("... ", end='') # just decor
            
            generated_text = generate_text(
                model, 
                args.model_type, 
                corpus.vocab, 
                device, 
                prompt_words, 
                n_words=75,
                temperature=0.8
            )
            
            print(generated_text) # Print the full text at once
            end_time = time.time()
            print(f"(Generated in {end_time - start_time:.2f}s)\n")
            
            # Log the full generation
            repl_logger.info(f"GENERATION: {generated_text}")