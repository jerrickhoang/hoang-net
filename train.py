from datasets import load_dataset

dataset = load_dataset("wikitext", "wikitext-103-raw-v1")

train_texts = dataset["train"]["text"]
val_texts   = dataset["validation"]["text"]


import pdb; pdb.set_trace()

