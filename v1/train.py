from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple, Optional
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from transformers import GPT2TokenizerFast


# ----------------------------
# Config
# ----------------------------

@dataclass(frozen=True)
class DataConfig:
    # Path to preprocessed data directory
    preprocessed_dir: str = "data/preprocessed"
    
    batch_size: int = 4
    shuffle: bool = True
    num_workers: int = 0  # Set to 0 on macOS to avoid multiprocessing issues
    pin_memory: bool = True


# ----------------------------
# Helpers
# ----------------------------

def get_tokenizer(tokenizer_name: str) -> GPT2TokenizerFast:
    tok = GPT2TokenizerFast.from_pretrained(tokenizer_name)
    tok.pad_token = tok.eos_token
    return tok


# ----------------------------
# PyTorch Dataset
# ----------------------------

class CausalLMDataset(Dataset):
    """
    Each item returns:
      input_ids: (T,)
      labels:    (T,)  (same as input_ids; shift is handled by loss in your model)
    """
    def __init__(self, blocks_tensor: torch.Tensor):
        # blocks_tensor shape: (num_blocks, block_size)
        self.blocks = blocks_tensor

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        x = self.blocks[idx]  # Already a tensor
        return {"input_ids": x, "labels": x.clone()}


# ----------------------------
# Build everything
# ----------------------------

def load_preprocessed_data(preprocessed_dir: str):
    """Load preprocessed data from disk."""
    preprocessed_dir = Path(preprocessed_dir)
    
    if not preprocessed_dir.exists():
        raise FileNotFoundError(
            f"Preprocessed data directory not found: {preprocessed_dir}\n"
            f"Please run preprocess.py first to create the preprocessed data."
        )
    
    print(f"Loading preprocessed data from {preprocessed_dir}...")
    
    # Load tensors
    train_blocks = torch.load(preprocessed_dir / "train_blocks.pt")
    val_blocks = torch.load(preprocessed_dir / "val_blocks.pt")
    test_blocks = torch.load(preprocessed_dir / "test_blocks.pt")
    
    # Load metadata
    metadata = torch.load(preprocessed_dir / "metadata.pt")
    
    print(f"Loaded {len(train_blocks)} train blocks, {len(val_blocks)} val blocks, {len(test_blocks)} test blocks")
    
    return train_blocks, val_blocks, test_blocks, metadata


def build_datasets_and_loaders(cfg: DataConfig):
    # Load preprocessed data
    train_blocks, val_blocks, test_blocks, metadata = load_preprocessed_data(cfg.preprocessed_dir)
    
    # Wrap into PyTorch datasets
    train_ds = CausalLMDataset(train_blocks)
    val_ds = CausalLMDataset(val_blocks)
    test_ds = CausalLMDataset(test_blocks)
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=cfg.shuffle,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=False,
    )
    
    # Load tokenizer
    tokenizer = get_tokenizer(metadata["tokenizer_name"])
    
    # Add tokenizer to metadata
    metadata["tokenizer"] = tokenizer
    
    return train_loader, val_loader, test_loader, metadata


def main():
    cfg = DataConfig(
        preprocessed_dir="data/preprocessed",
        batch_size=4,
        num_workers=0,  # Set to 0 on macOS to avoid multiprocessing issues
    )

    train_loader, val_loader, test_loader, meta = build_datasets_and_loaders(cfg)

    print("\nDataset info:")
    print("Vocab size:", meta["vocab_size"])
    print("Block size:", meta["block_size"])
    print("Train tokens:", meta["train_num_tokens"], "Blocks:", meta["train_num_blocks"])
    print("Val   tokens:", meta["val_num_tokens"],   "Blocks:", meta["val_num_blocks"])
    print("Test  tokens:", meta["test_num_tokens"],  "Blocks:", meta["test_num_blocks"])

    batch = next(iter(train_loader))
    print("\nBatch info:")
    print("Batch input_ids shape:", batch["input_ids"].shape)  # [B, T]
    print("Batch labels shape:", batch["labels"].shape)

    # Decode a small snippet for sanity
    tok = meta["tokenizer"]
    snippet = tok.decode(batch["input_ids"][0, :80].tolist())
    print("\nDecoded snippet:\n", snippet)


if __name__ == "__main__":
    main()
