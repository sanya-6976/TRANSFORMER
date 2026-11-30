import torch

from tasks.data.batch_loader import get_batch
from tasks.data.prepare_bpe_data import prepare_bpe_data
from tasks.model.gpt_model import GPTModel
from tasks.model.language_model_loss import LanguageModelLoss

def main():

    torch.manual_seed(42)

    # 1. Configuration
    batch_size = 4
    block_size = 64
    vocab_size = 569

    embedding_dim = 128
    num_heads = 4
    num_layers = 6
    expansion_factor = 4