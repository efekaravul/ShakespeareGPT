"""Data download, character tokenizer and batching / Veri indirme, karakter tokenizer'ı ve batch üretimi."""

import os
import torch
import urllib.request

SHAKESPEARE_URL = "https://raw.githubusercontent.com/atilsamancioglu/ShakespeareInput/refs/heads/main/input.txt"
DATA_PATH = "data/shakespeare.txt"


def download_shakespeare():
    if os.path.exists(DATA_PATH):
        print("Data file exists, skipping")
        return

    os.makedirs("data", exist_ok=True)
    urllib.request.urlretrieve(SHAKESPEARE_URL, DATA_PATH)


def read_text() -> str:
    download_shakespeare()
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        return file.read()


class CharacterTokenizer:
    """Every unique character is one token / Her benzersiz karakter bir token'dır."""

    def __init__(self, text: str):
        self.characters = sorted(list(set(text)))
        self.vocab_size = len(self.characters)

        self.char_to_id = {char: index for index, char in enumerate(self.characters)}
        self.id_to_char = {index: char for index, char in enumerate(self.characters)}

    def encode(self, text: str) -> list:
        return [self.char_to_id[char] for char in text]

    def decode(self, ids) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return "".join(self.id_to_char[i] for i in ids)


def load_data(train_split: float = 0.9):
    text = read_text()
    tokenizer = CharacterTokenizer(text)
    print(f"Vocab size: {tokenizer.vocab_size}")

    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    # Sequential split: the last 10% of the text is the test set.
    # Sıralı bölme: metnin son %10'u test kümesidir.
    split_index = int(train_split * len(data))
    train_data = data[:split_index]
    test_data = data[split_index:]

    print(f"Train size: {len(train_data):,}")
    print(f"Test size: {len(test_data):,}")

    return train_data, test_data, tokenizer


def get_batch(data: torch.Tensor, block_size: int, batch_size: int):
    """Random windows; y is x shifted one character to the right.

    Rastgele pencereler; y, x'in bir karakter sağa kaydırılmış halidir.
    """
    max_start = len(data) - block_size - 1
    positions = torch.randint(max_start, (batch_size,))

    x = torch.stack([data[pos:pos + block_size] for pos in positions])
    y = torch.stack([data[pos + 1:pos + block_size + 1] for pos in positions])
    return x, y


if __name__ == "__main__":
    train_data, test_data, tokenizer = load_data()
    x, y = get_batch(train_data, 256, 5)
    print(x.shape, y.shape)
    print(repr(tokenizer.decode(x[0][:60])))
