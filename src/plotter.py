# src/plotter.py
# This script reads a log file from the 'logs' folder,
# parses the train/validation losses, and saves a
# plot as a .png file in the parent directory.

import re
import os
import argparse
import matplotlib.pyplot as plt

def parse_log(log_path):
    """
    Parses a log file to extract epoch, train loss, and valid loss.
    """
    loss_regex = re.compile(r"\| Train Loss:\s+(\d+\.\d+) \| Valid Loss:\s+(\d+\.\d+)")
    
    train_losses = []
    valid_losses = []
    
    try:
        with open(log_path, 'r') as f:
            for line in f:
                match = loss_regex.search(line)
                if match:
                    train_loss = float(match.group(1))
                    valid_loss = float(match.group(2))
                    
                    train_losses.append(train_loss)
                    valid_losses.append(valid_loss)
                    
    except FileNotFoundError:
        print(f"Error: Log file not found at {log_path}")
        return None, None

    print(f"Found {len(train_losses)} epochs of data in {log_path}")
    return train_losses, valid_losses

def create_plot(run_name, train_losses, valid_losses):
    """
    Creates and saves a loss plot using Matplotlib.
    """
    
    epochs = range(1, len(train_losses) + 1)
    
    plt.figure(figsize=(10, 6))
    
    plt.plot(epochs, train_losses, 'b-o', label='Training Loss')
    plt.plot(epochs, valid_losses, 'r-o', label='Validation Loss')
    
    best_loss = min(valid_losses)
    best_epoch = valid_losses.index(best_loss) + 1 # +1 because epochs are 1-indexed
    plt.axvline(best_epoch, linestyle='--', color='gray', label=f'Best Model (Epoch {best_epoch}) @ {best_loss:.2f}')
    
    # Add labels and title
    plt.title(f'Training and Validation Loss for "{run_name}"')
    plt.xlabel('Epochs')
    plt.ylabel('Loss (Cross-Entropy)')
    plt.legend()
    plt.grid(True)
    
    save_path = os.path.join('..', f"{run_name}_loss_plot.png")
    plt.savefig(save_path)
    print(f"Plot saved to '{save_path}'")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate plots from training logs.')
    
    parser.add_argument('--run_name', type=str, required=True,
                        help='The run_name to find the log for (e.g., "lstm_best_fit")')
    parser.add_argument('--log_dir', type=str, default='logs',
                        help='Directory where log files are stored (relative to src)')
    
    args = parser.parse_args()
    
    log_file_path = None
    
    # Find the log file
    try:
        for fname in os.listdir(args.log_dir):
            if fname.startswith(args.run_name):
                log_file_path = os.path.join(args.log_dir, fname)
                break 
    except FileNotFoundError:
        print(f"Error: Log directory not found at '{args.log_dir}'.")
        print("Please make sure you are running this script from the 'src/' directory.")
        exit()
            
    if log_file_path is None:
        print(f"Error: No log file found in '{args.log_dir}' starting with '{args.run_name}'")
    else:
        # 1. Parse the log file
        train_losses, valid_losses = parse_log(log_file_path)
        
        # 2. Create the plot
        if train_losses:
            create_plot(args.run_name, train_losses, valid_losses)