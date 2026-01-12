from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import GPT2TokenizerFast


# ----------------------------
# Config
# ----------------------------

@dataclass(frozen=True)
class PreprocessConfig:
    dataset_name: str = "wikitext"
    dataset_config: str = "wikitext-103-raw-v1"
    text_field: str = "text"
    
    block_size: int = 1024
    drop_empty_lines: bool = False
    
    max_lines_train: Optional[int] = None
    max_lines_val: Optional[int] = None
    max_lines_test: Optional[int] = None
    
    tokenizer_name: str = "gpt2"
    
    output_dir: str = "data/preprocessed"


# ----------------------------
# Helpers
# ----------------------------

def _maybe_trim(lines: Sequence[str], max_lines: Optional[int]) -> List[str]:
    if max_lines is None:
        return list(lines)
    return list(lines[:max_lines])


def load_wikitext103_raw(cfg: PreprocessConfig):
    print("Loading dataset...")
    ds = load_dataset(cfg.dataset_name, cfg.dataset_config)
    
    print("Extracting text fields...")
    train_lines = _maybe_trim(ds["train"][cfg.text_field], cfg.max_lines_train)
    val_lines = _maybe_trim(ds["validation"][cfg.text_field], cfg.max_lines_val)
    test_lines = _maybe_trim(ds["test"][cfg.text_field], cfg.max_lines_test)
    
    if cfg.drop_empty_lines:
        train_lines = [s for s in train_lines if s.strip() != ""]
        val_lines = [s for s in val_lines if s.strip() != ""]
        test_lines = [s for s in test_lines if s.strip() != ""]
    
    print(f"Loaded {len(train_lines)} train lines, {len(val_lines)} val lines, {len(test_lines)} test lines")
    return train_lines, val_lines, test_lines


def join_lines_to_text(lines: Sequence[str]) -> str:
    return "\n".join(lines)


def get_tokenizer(cfg: PreprocessConfig) -> GPT2TokenizerFast:
    tok = GPT2TokenizerFast.from_pretrained(cfg.tokenizer_name)
    tok.pad_token = tok.eos_token
    return tok


def tokenize_text(tok: GPT2TokenizerFast, text: str) -> List[int]:
    return tok(text, return_attention_mask=False)["input_ids"]


def chunk_token_ids(token_ids: Sequence[int], block_size: int) -> List[List[int]]:
    """Split a long token stream into fixed-length blocks."""
    if block_size <= 0:
        raise ValueError("block_size must be > 0")
    
    n_full_blocks = len(token_ids) // block_size
    if n_full_blocks == 0:
        raise ValueError(
            f"Not enough tokens ({len(token_ids)}) for block_size={block_size}."
        )
    
    usable = token_ids[: n_full_blocks * block_size]
    return [list(usable[i:i + block_size]) for i in range(0, len(usable), block_size)]


# ----------------------------
# Main preprocessing
# ----------------------------

def preprocess(cfg: PreprocessConfig):
    # Create output directory
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1) Load raw dataset
    train_lines, val_lines, test_lines = load_wikitext103_raw(cfg)
    
    # 2) Join lines into text
    print("Joining lines into text...")
    train_text = join_lines_to_text(train_lines)
    val_text = join_lines_to_text(val_lines)
    test_text = join_lines_to_text(test_lines)
    del train_lines, val_lines, test_lines
    
    # 3) Tokenize
    print("Tokenizing text (this may take a while)...")
    tok = get_tokenizer(cfg)
    train_ids = tokenize_text(tok, train_text)
    val_ids = tokenize_text(tok, val_text)
    test_ids = tokenize_text(tok, test_text)
    del train_text, val_text, test_text
    
    # 4) Chunk into blocks
    print("Chunking into blocks...")
    train_blocks = chunk_token_ids(train_ids, cfg.block_size)
    val_blocks = chunk_token_ids(val_ids, cfg.block_size)
    test_blocks = chunk_token_ids(test_ids, cfg.block_size)
    
    # 5) Convert to tensors and save
    print("Saving preprocessed data...")
    train_tensors = torch.tensor(train_blocks, dtype=torch.long)
    val_tensors = torch.tensor(val_blocks, dtype=torch.long)
    test_tensors = torch.tensor(test_blocks, dtype=torch.long)
    
    torch.save(train_tensors, output_dir / "train_blocks.pt")
    torch.save(val_tensors, output_dir / "val_blocks.pt")
    torch.save(test_tensors, output_dir / "test_blocks.pt")
    
    # Save metadata
    metadata = {
        "tokenizer_name": cfg.tokenizer_name,
        "vocab_size": tok.vocab_size,
        "block_size": cfg.block_size,
        "train_num_tokens": len(train_ids),
        "val_num_tokens": len(val_ids),
        "test_num_tokens": len(test_ids),
        "train_num_blocks": len(train_blocks),
        "val_num_blocks": len(val_blocks),
        "test_num_blocks": len(test_blocks),
    }
    torch.save(metadata, output_dir / "metadata.pt")
    
    print(f"\nPreprocessing complete!")
    print(f"Output directory: {output_dir}")
    print(f"Train blocks: {len(train_blocks)}")
    print(f"Val blocks: {len(val_blocks)}")
    print(f"Test blocks: {len(test_blocks)}")
    print(f"Vocab size: {metadata['vocab_size']}")


def main():
    cfg = PreprocessConfig(
        block_size=1024,
        drop_empty_lines=False,
        # Uncomment for quick testing:
        # max_lines_train=20000,
        # max_lines_val=2000,
        # max_lines_test=2000,
    )
    
    preprocess(cfg)


if __name__ == "__main__":
    main()

