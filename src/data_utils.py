# data_utils.py
# This file contains all logic for loading, cleaning,
# and batching the text data from the given data.

import os  # Used to work with file paths (e.g., os.path.join)
import re  # Stands for "Regular Expressions," used for finding and replacing text
import torch # The main PyTorch library
from collections import Counter # A tool to help us count word frequencies

# 1. Vocabulary Class
# A vocabulary maps each unique word (token) in our text to a
# unique integer ID. This is how the model "understands" words.

class Vocabulary:
    def __init__(self):
        """
        Initializes the vocabulary.
        word_to_idx: A dictionary mapping string words to integer IDs.
        idx_to_word: A list mapping integer IDs back to string words.
        """
        self.idx = 0
        # {'it': 0, 'is': 1, 'a': 2, ...}
        self.word_to_idx = {}
        # ['it', 'is', 'a', ...]
        self.idx_to_word = []

    def add_word(self, word):
        """Adds a new, unique word to the vocabulary."""
        
        if word not in self.word_to_idx:
            # Map the word (string) to the current index (int)
            self.word_to_idx[word] = self.idx
            self.idx_to_word.append(word)
            # Increment the index for the *next* new word
            self.idx += 1

    def __len__(self):
        """Lets us call len(vocab) to get the total number of unique words."""
        # The length is simply the number of words in our list
        return len(self.idx_to_word)

# 2. Corpus Class
# This class handles the entire data pipeline:
# 1. Loads the .txt file.
# 2. Cleans the Gutenberg headers/footers.
# 3. Cleans the text (lowercase, punctuation).
# 4. Builds the vocabulary.
# 5. Converts the entire book into a single tensor of IDs.
# 6. Splits the tensor into train, validation, and test sets.

class Corpus:
    def __init__(self, data_folder_path):
        """
        Initializes and processes the entire corpus.
        'data_folder_path' should be the path to your 'dataset' folder.
        """
        self.vocab = Vocabulary()
        # Define the full path to the text file
        self.dataset_path = os.path.join(data_folder_path, 'Pride_and_Prejudice-Jane_Austen.txt')

        # 1. Load and clean the raw text from the file
        raw_text = self.load_and_clean_text()
        
        # 2. Tokenize, spliting the text by one or more spaces (e.g., '  ')
        tokens = re.split(r'\s+', raw_text)

        # 3. Build the vocabulary,
        # Counter creates a dictionary of word frequencies: {'the': 7000, 'and': 6500, ...}
        word_counts = Counter(tokens)
        
        # Add every unique word to our vocabulary object
        for word in word_counts:
            self.vocab.add_word(word)

        # 4. "Tensor-ize" the text
        # Convert the long list of word strings into a 1D tensor of integer IDs
        self.token_ids = self.text_to_tensor(tokens)
        
        # 5. Split into Train, Validation, and Test sets
        # We'll use an 80/10/10 split
        num_tokens = len(self.token_ids)
        split_1 = int(num_tokens * 0.8) # 80% mark
        split_2 = int(num_tokens * 0.9) # 90% mark
        
        self.train_ids = self.token_ids[:split_1] # beginning to 80%
        self.valid_ids = self.token_ids[split_1:split_2] # 80% to 90%
        self.test_ids = self.token_ids[split_2:] # 90% to end

    def load_and_clean_text(self):
        """Reads the .txt file and removes Gutenberg headers/footers and special chars."""
        
        # Open the file in read mode ('r') with utf-8 encoding
        with open(self.dataset_path, 'r', encoding='utf-8') as f:
            full_text = f.read()
            
        # Find the start of the book's content, if found remove the markers
        start_marker = '***START OF THE PROJECT GUTENBERG EBOOK PRIDE AND PREJUDICE***'
        try:
            start_index = full_text.index(start_marker) + len(start_marker)
        except ValueError:
            print("Warning: Start marker not found. Using beginning of file.")
            start_index = 0
            
        end_marker = '***END OF THE PROJECT GUTENBERG EBOOK PRIDE AND PREJUDICE***'
        try:
            end_index = full_text.index(end_marker)
        except ValueError:
            print("Warning: End marker not found. Using end of file.")
            end_index = len(full_text)

        book_text = full_text[start_index:end_index]
        
        # 1. Convert everything to lowercase, remove italics '_' markers
        book_text = book_text.lower()
        book_text = re.sub(r'_', '', book_text)
        book_text = re.sub(r'chapter \w+', '', book_text) # remove headings
        book_text = re.sub(r'[^a-z0-9.,!?\']+', ' ', book_text) # anything besude the set -> remove
        book_text = re.sub(r'([.,!?])', r' \1 ', book_text) # add space around punctuation
        book_text = re.sub(r'\s{2,}', ' ', book_text).strip() # extra spaces
        
        return book_text

    def text_to_tensor(self, tokens):
        """Converts a list of word strings into a 1D PyTorch tensor of IDs."""
        
        ids = []
        for word in tokens:
            ids.append(self.vocab.word_to_idx[word])
            
        # 'dtype=torch.long' is important; it'f for 64-bit integers.
        return torch.tensor(ids, dtype=torch.long)


# Batch function
def create_batches(data_tensor, batch_size, device):
    """
    Takes a 1D tensor of token IDs and reshapes it into a 2D tensor
    of (sequence_length, batch_size) for efficient training.
    """
    
    # data_tensor is a 1D tensor (e.g., [0, 5, 2, 7, 10, 11, ...])
    num_tokens = data_tensor.size(0)
    
    # Find the number of full batches which can be made.
    num_batches = num_tokens // batch_size
    
    # Trim the data to be a perfect multiple of batch_size
    trimmed_data = data_tensor[:num_batches * batch_size]
    
    # Reshapeing the data.
    # .view(batch_size, -1):
    # The result is a 2D tensor. For batch_size=4:
    # [ 0,  5,  2,  7, 10, ... ]
    # [ 1,  8,  3,  4, 11, ... ]
    # [ 2, 10, 15, 20, 12, ... ]
    # [ 3, 11,  6,  8, 13, ... ]
    batched_data = trimmed_data.view(batch_size, -1)
    
    # Transpose the data.
    # .t() transposes the 2D tensor so that time/sequence is the first dimension.
    # RNNs/LSTMs expect: (sequence_length, batch_size)
    # [ 0,  1,  2,  3 ]  (first time step)
    # [ 5,  8, 10, 11]  (second time step)
    # [ 2,  3, 15,  6 ]
    # ...
    # .contiguous() makes sure the tensor is stored in a continuous block of memory,
    # which is required after a transpose.
    # .to(device) moves this large tensor to the GPU (e.g., 'cuda') or CPU.
    return batched_data.t().contiguous().to(device)


def get_batch(batched_data, i, seq_len):
    """
    This function is called during our training loop to get a single
    chunk of data (one batch) from our pre-batched tensor.
    
    batched_data: The (full_sequence_len, batch_size) tensor from create_batches
    i: The starting index of the sequence slice (e.g., 0, 35, 70, ...)
    seq_len: How long each sequence should be (e.g., 35 tokens)
    """
    
    # Ensure we don't try to read past the end of the data
    # We need one extra token for the target, so we subtract 1
    seq_len = min(seq_len, batched_data.size(0) - 1 - i)
    
    # --- This is the key insight for language modeling ---
    # The input (x) is a slice of data.
    # The target (y) is that *same slice, shifted one token forward*.
    
    # Input (x): from index i up to (i + seq_len)
    # E.g., if i=0, seq_len=5: [rows 0, 1, 2, 3, 4] ("it", "is", "a", "truth", "universally")
    input_seq = batched_data[i : i + seq_len]
    
    # Target (y): from index (i+1) up to (i + 1 + seq_len)
    # E.g., if i=0, seq_len=5: [rows 1, 2, 3, 4, 5] ("is", "a", "truth", "universally", "acknowledged")
    # The shape is (seq_len, batch_size)
    target_seq = batched_data[i + 1 : i + 1 + seq_len]
    
    # We must flatten the target tensor from (seq_len, batch_size)
    # to (seq_len * batch_size) because the PyTorch CrossEntropyLoss
    # function expects a 1D tensor of targets.
    return input_seq, target_seq.view(-1)

# Run this funtion directly to see if it works. Test Block
if __name__ == '__main__':
    # This will load, clean, and tokenize the text
    corpus = Corpus('../dataset')
    
    print(f"--- Corpus Test ---")
    print(f"Vocabulary size: {len(corpus.vocab)}")
    print(f"First 10 words in vocab: {corpus.vocab.idx_to_word[:10]}")
    print(f"First 10 token IDs: {corpus.token_ids[:10]}")
    print(f"Total tokens: {len(corpus.token_ids)}")
    print(f"Train tokens: {len(corpus.train_ids)}")
    print(f"Valid tokens: {len(corpus.valid_ids)}")
    print(f"Test tokens:  {len(corpus.test_ids)}")

    device = torch.device('cpu') # for testing cpu is fine.
    batch_size = 4
    seq_len = 5
    
    # Create the 2D tensor for training
    train_batches = create_batches(corpus.train_ids, batch_size, device)
    print(f"\n--- Batching Test ---")
    print(f"Original train data shape: {corpus.train_ids.shape}")
    print(f"Batched data shape (seq_len, batch_size): {train_batches.shape}")
    
    # Get the first batch (i=0)
    inputs, targets = get_batch(train_batches, 0, seq_len)
    
    print(f"\n--- Single Batch Test ---")
    print(f"Input shape (seq_len, batch_size): {inputs.shape}")
    print(f"Target shape (seq_len * batch_size): {targets.shape}")
    
    print("\n--- Example Batch ---")
    print("Inputs (as IDs):")
    print(inputs)
    print("\nTargets (as IDs):")
    print(targets)