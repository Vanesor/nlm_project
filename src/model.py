# model.py
# This file defines our neural network architectures.
# We will build our models as classes, which is the standard way in PyTorch.

import torch
import torch.nn as nn
import math

# --- 1. The LSTM Language Model ---=
# It inherits from 'nn.Module', which is the base class for all
# neural network models in PyTorch.
class LSTMLanguageModel(nn.Module):
    
    # --- The 'init' (initialize) method ---
    # This is the "constructor." It runs once when we first create the model.
    # Its job is to define all the "layers" (the building blocks) our model will need.
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, dropout):
        """
        Initializes all the layers of the LSTM model.
        
        Args:
            vocab_size (int): The number of unique words in our vocabulary
                              (e.g., 10,000)
            embed_size (int): The length of the "word vector" we want to create
                              (e.g., 256). This is a "hyperparameter" we can tune.
            hidden_size (int): The number of "neurons" in our LSTM's memory
                               (e.g., 512). This is another hyperparameter.
            num_layers (int): How many LSTM layers to stack on top of each other
                              (e.g., 2). More layers = more powerful, but slower.
            dropout (float): A number between 0.0 and 1.0. This is a technique
                             to prevent overfitting. It randomly "turns off"
                             a fraction of neurons during training to make the
                             model more robust.
        """
        super(LSTMLanguageModel, self).__init__()
        
        # 1. The Embedding Layer
        # What it does: This is a simple "lookup table." It maps a word ID (an int)
        # to a dense vector (a list of numbers).
        # Example: 'the' (ID: 5) -> [0.1, -0.4, 0.7, ..., 0.2] (a vector of length 'embed_size')
        # The model "learns" the best vector for each word during training.
        # 'vocab_size' = how many words in the table
        # 'embed_size' = how long each word's vector should be
        self.embedding = nn.Embedding(vocab_size, embed_size)

        # 2. The LSTM Layer
        # This is the "memory" of the model. It will process the sequence of
        # word vectors one by one and keep track of the "context."
        # 'input_size=embed_size': The LSTM expects to receive word vectors
        #                          of this size.
        # 'hidden_size=hidden_size': The size of its internal memory.
        # 'num_layers=num_layers': How many LSTMs to stack.
        # 'dropout=dropout': Applies dropout *between* LSTM layers (if num_layers > 1).
        # 'batch_first=False': This is a small but important detail.
        #                      Our data_utils.py script prepares data in the
        #                      shape (sequence_length, batch_size).
        #                      Setting batch_first=False tells the LSTM to expect
        #                      this specific shape.
        self.lstm = nn.LSTM(input_size=embed_size,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            dropout=dropout,
                            batch_first=False) # Important!

        # 3. The "Head" or "Decoder" Layer (a regular Linear layer)
        # What it does: The LSTM outputs a "thought vector" (of length 'hidden_size').
        # This layer's job is to take that "thought" and project it back
        # to the size of our vocabulary.
        # The output will be a long vector (length 'vocab_size') of raw numbers
        # (called "logits"), with one number for every word in our vocab.
        # 'in_features=hidden_size': It takes the LSTM's output.
        # 'out_features=vocab_size': It outputs a score for every possible next word.
        self.decoder = nn.Linear(hidden_size, vocab_size)
        
        # We also store the hidden size, as we'll need it
        self.hidden_size = hidden_size
        self.num_layers = num_layers

    # 'forward' method. It defines *how data flows through*
    # the layers we just defined. This is what PyTorch will be calling during training.
    def forward(self, input_ids, hidden_state):
        """
        Defines the forward pass of the model.
        
        Args:
            input_ids (Tensor): A tensor of word IDs.
                                Shape: (sequence_length, batch_size)
            hidden_state (tuple): The previous hidden state of the LSTM.
                                  (a tuple of (h_n, c_n))
        
        Returns:
            output_logits (Tensor): The raw scores for the next word.
                                    Shape: (sequence_length * batch_size, vocab_size)
            hidden_state (tuple): The new, updated hidden state.
        """
        
        # input_ids shape: (sequence_length, batch_size)
        # embedding_out shape: (sequence_length, batch_size, embed_size)
        embedding_out = self.embedding(input_ids)
        
        # lstm_out shape: (sequence_length, batch_size, hidden_size)
        #    This is the "output" at every time step (for every word).
        #
        # hidden_state (tuple): This is the new hidden state, which we will
        #                       pass to the next batch of data.
        lstm_out, hidden_state = self.lstm(embedding_out, hidden_state)
        
        # We need to reshape the LSTM output before we can send it to
        # a simple Linear layer.
        # .view(-1, self.hidden_size) "flattens" the first two dimensions.
        # Shape becomes: (sequence_length * batch_size, hidden_size)
        #
        # Pass this 2D tensor to our decoder
        # output_logits shape: (sequence_length * batch_size, vocab_size)
        # This is a big list of predictions.
        output_logits = self.decoder(lstm_out.view(-1, self.hidden_size))
        
        return output_logits, hidden_state

    def init_hidden(self, batch_size, device):
        """
        Creates an "empty" hidden state (a tensor of all zeros)
        to start a new sequence (like at the beginning of an epoch).
        An LSTM's hidden state is a *tuple* of two tensors:
        1. h_n: The "hidden state" (the short-term memory)
        2. c_n: The "cell state" (the long-term memory)
        
        Args:
            batch_size (int): The batch size we're using.
            device (torch.device): The device (e.g., 'cuda' or 'cpu') to create
                                   the tensors on.
        """
        # Create a zero-tensor for the hidden state (h_n)
        # Shape: (num_layers, batch_size, hidden_size)
        h_0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
        
        # Create a zero-tensor for the cell state (c_n)
        # Shape: (num_layers, batch_size, hidden_size)
        c_0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
        
        # Return them as a tuple
        return (h_0, c_0)

# --- 2. The Positional Encoding Module ---
# A Transformer model, unlike an LSTM, looks at all words at once.
# It has no built-in sense of "order." We must manually add
# information about each word's position in the sentence.
# This module creates a unique "fingerprint" vector for each position.

class PositionalEncoding(nn.Module):
    def __init__(self, embed_size, dropout, max_len=5000):
        """
        Initializes the Positional Encoding layer.
        
        Args:
            embed_size (int): The size of the word embedding (e.g., 256).
                              The positional encoding MUST be the same size.
            dropout (float): The dropout rate.
            max_len (int): The maximum possible sequence length.
        """
        super(PositionalEncoding, self).__init__()
        # We use nn.Dropout to randomly drop some of the encoding.
        self.dropout = nn.Dropout(p=dropout)

        # This is a standard formula that uses sine and cosine waves
        # to create unique positional fingerprints.Create a blank tensor of shape (max_len, 1)
        position = torch.arange(max_len).unsqueeze(1)
        
        # It creates a series of decreasing frequencies.
        div_term = torch.exp(torch.arange(0, embed_size, 2) * (-math.log(10000.0) / embed_size))
        
        # Create the full positional encoding matrix
        # Shape: (max_len, embed_size)
        pe = torch.zeros(max_len, embed_size)
        
        # Apply 'sin' to all even indices (0, 2, 4, ...)
        pe[:, 0::2] = torch.sin(position * div_term)
        # Apply 'cos' to all odd indices (1, 3, 5, ...)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Add a "batch" dimension
        # Shape: (max_len, 1, embed_size) -> (1, max_len, embed_size)
        # Format: (seq_len, batch_size, embed_size), nned to transpose
        pe = pe.unsqueeze(0).transpose(0, 1) # Shape: (max_len, 1, embed_size)

        # The positional encoding is fixed.
        self.register_buffer('pe', pe) # permanent part of the model

    def forward(self, x):
        """
        Takes the word embedding 'x' and adds the positional encoding.
        
        Args:
            x (Tensor): The word embeddings. Shape: (sequence_length, batch_size, embed_size)
        
        Returns:
            Tensor: The word embeddings + positional encodings. 
            Shape: (sequence_length, batch_size, embed_size)
        """
        # x.size(0) is the length of the current sequence
        # add the positional encoding 'pe' (up to that length) to
        # the word embedding 'x'.
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


# --- 3. The Transformer Language Model ---
# It uses PyTorch's built-in Transformer "blocks" to learn the language.

class TransformerLanguageModel(nn.Module):
    def __init__(self, vocab_size, embed_size, num_heads, hidden_size, num_layers, dropout):
        """
        Initializes all the layers of the Transformer model.
        
        Args:
            vocab_size (int): How many unique words (e.g., 6428)
            embed_size (int): The size of the word vector (e.g., 256)
            num_heads (int): The number of "attention heads" in the Transformer.  Must be divisible by embed_size.
            hidden_size (int): The "feedforward" dimension inside the Transformer (e.g., 1024)
            num_layers (int): How many Transformer blocks to stack (e.g., 3)
            dropout (float): The dropout rate.
        """
        super(TransformerLanguageModel, self).__init__()
        self.model_type = 'Transformer'
        self.embed_size = embed_size

        # 1. Token Embedding Layer
        # (Same as the LSTM)
        self.embedding = nn.Embedding(vocab_size, embed_size)
        
        # 2. Positional Encoding Layer
        self.pos_encoder = PositionalEncoding(embed_size, dropout)
        
        # 3. The Transformer Encoder Layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_size, # The input/output size
            nhead=num_heads,      # The number of attention heads
            dim_feedforward=hidden_size, # The "expansion" size inside
            dropout=dropout,
            batch_first=False # (seq_len, batch_size)
        )
        
        # 4. The Transformer Encoder
        # This takes a single block (encoder_layer) and stacks it 'num_layers' times.
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 5. The Decoder Head
        # (Same as the LSTM) - takes the Transformer's output and maps
        # it back to scores for each word in the vocabulary.
        self.decoder = nn.Linear(embed_size, vocab_size)

    def _generate_square_subsequent_mask(self, sz):
        """
        Generates a "causal mask" or "look-ahead mask."
        A Transformer LM must be prevented from "cheating" by
        looking at future words. This mask forces it to only
        look at the current word and past words.
        
        It creates a square matrix of -inf (minus infinity).
        
        Example for sz=3 (e.g., "it is a"):
           [ 0., -inf, -inf]  (for "it", can't see "is" or "a")
           [ 0.,   0., -inf]  (for "is", can see "it" and "is")
           [ 0.,   0.,   0.]  (for "a", can see "it", "is", and "a")
        """
        # torch.triu returns the upper triangular part of a matrix
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, input_ids, hidden_state=None):
        """
        Defines the forward pass.
        
        Args:
            input_ids (Tensor): Word IDs. Shape: (sequence_length, batch_size)
            hidden_state: *Ignored*. This is here ONLY to make this model
                          compatible with the same training loop as the LSTM.
        
        Returns:
            output_logits (Tensor): Shape: (sequence_length * batch_size, vocab_size)
            hidden_state (None): Returns None, as it has no hidden state to pass.
        """
        
        # 1. Get the sequence length
        seq_len = input_ids.size(0)
        
        # 2. Create the causal mask
        mask = self._generate_square_subsequent_mask(seq_len).to(input_ids.device)
        
        # 3. Embedding + Positional Encoding
        # input_ids shape: (seq_len, batch_size)
        # embed_out shape: (seq_len, batch_size, embed_size)
        embed_out = self.embedding(input_ids) * math.sqrt(self.embed_size)
        pos_out = self.pos_encoder(embed_out)
        
        # 4. Transformer Encoder
        # transformer_out shape: (seq_len, batch_size, embed_size)
        transformer_out = self.transformer_encoder(pos_out, mask)
        
        # 5. Decoder
        # Reshape to (seq_len * batch_size, embed_size)
        transformer_out_flat = transformer_out.view(-1, self.embed_size)
        # Decode to (seq_len * batch_size, vocab_size)
        output_logits = self.decoder(transformer_out_flat)
        
        # Return the logits, and 'None' for the hidden state
        return output_logits, None