"""Training loop / Eğitim döngüsü.

Hyperparameters default to the course configuration (~10.8M parameters, GPU recommended).
Each one can be overridden with an environment variable of the same name, e.g. for a
smaller CPU run:

Hiperparametreler varsayılan olarak ders konfigürasyonudur (~10.8M parametre, GPU önerilir).
Her biri aynı isimli bir ortam değişkeniyle değiştirilebilir, örn. küçük bir CPU eğitimi için:

    EMBEDDING_DIM=256 NUM_LAYERS=4 BLOCK_SIZE=128 BATCH_SIZE=32 python train.py
"""

import json
import os
import time
import torch
from model import GPT
from dataset import load_data, get_batch


def _env(name, default):
    return type(default)(os.environ.get(name, default))


EMBEDDING_DIM = _env("EMBEDDING_DIM", 384)
NUM_HEADS = _env("NUM_HEADS", 6)
NUM_LAYERS = _env("NUM_LAYERS", 6)
BLOCK_SIZE = _env("BLOCK_SIZE", 256)
DROPOUT = _env("DROPOUT", 0.1)
BATCH_SIZE = _env("BATCH_SIZE", 64)
MAX_ITERS = _env("MAX_ITERS", 5000)
EVAL_INTERVAL = _env("EVAL_INTERVAL", 500)
EVAL_ITERS = _env("EVAL_ITERS", 100)
LEARNING_RATE = _env("LEARNING_RATE", 3e-4)
WARMUP_ITERS = _env("WARMUP_ITERS", 100)
SEED = _env("SEED", 1337)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_PATH = "checkpoints/model.pt"
LOG_PATH = "checkpoints/training_log.json"


def get_learning_rate(iteration):
    # Linear warmup, then constant / Doğrusal ısınma, sonra sabit
    if iteration < WARMUP_ITERS:
        return LEARNING_RATE * (iteration + 1) / WARMUP_ITERS
    return LEARNING_RATE


@torch.no_grad()
def evaluate(model, train_data, test_data):
    model.eval()
    results = {}
    for name, data in [("train", train_data), ("test", test_data)]:
        total_loss = 0.0
        for _ in range(EVAL_ITERS):
            x, y = get_batch(data, BLOCK_SIZE, BATCH_SIZE)
            x, y = x.to(DEVICE), y.to(DEVICE)
            _, loss = model(x, y)
            total_loss += loss.item()
        results[name] = total_loss / EVAL_ITERS
    model.train()
    return results


@torch.no_grad()
def generate_sample(model, tokenizer, prompt="ROMEO: ", max_new_tokens=200):
    model.eval()
    input_ids = torch.tensor(tokenizer.encode(prompt), dtype=torch.long, device=DEVICE).unsqueeze(0)
    output_ids = model.generate(input_ids, max_new_tokens=max_new_tokens)
    model.train()
    return tokenizer.decode(output_ids[0])


def train():
    torch.manual_seed(SEED)
    train_data, test_data, tokenizer = load_data()
    vocab_size = tokenizer.vocab_size

    config = {
        "vocab_size": vocab_size,
        "embedding_dim": EMBEDDING_DIM,
        "num_heads": NUM_HEADS,
        "num_layers": NUM_LAYERS,
        "block_size": BLOCK_SIZE,
        "dropout": DROPOUT,
    }
    print(f"Device: {DEVICE} | config: {config} | batch {BATCH_SIZE} | iters {MAX_ITERS}")

    model = GPT(**config).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    os.makedirs("checkpoints", exist_ok=True)
    history = []
    start_time = time.time()

    for iteration in range(MAX_ITERS):
        lr = get_learning_rate(iteration)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        x, y = get_batch(train_data, BLOCK_SIZE, BATCH_SIZE)
        x, y = x.to(DEVICE), y.to(DEVICE)

        _, loss = model(x, y)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if iteration % EVAL_INTERVAL == 0 or iteration == MAX_ITERS - 1:
            losses = evaluate(model, train_data, test_data)
            elapsed = time.time() - start_time
            history.append({"iter": iteration, **losses, "lr": lr, "elapsed_s": round(elapsed, 1)})

            print(f"Iter {iteration:5d} | train {losses['train']:.4f} | test {losses['test']:.4f} "
                  f"| lr {lr:.2e} | {elapsed:.0f}s", flush=True)

            if iteration > 0:
                print(generate_sample(model, tokenizer), flush=True)
                print("-" * 60, flush=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "iteration": MAX_ITERS,
        "test_loss": losses["test"],
        "config": config,
    }
    torch.save(checkpoint, CHECKPOINT_PATH)

    total_time = time.time() - start_time
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        json.dump({"config": config, "batch_size": BATCH_SIZE, "max_iters": MAX_ITERS,
                   "learning_rate": LEARNING_RATE, "device": str(DEVICE),
                   "total_time_s": round(total_time, 1), "history": history}, f, indent=2)

    print(f"Total Time: {total_time:.0f}s")
    print(f"Final test loss: {losses['test']:.4f}")
    print(f"Model saved in {CHECKPOINT_PATH}")


if __name__ == "__main__":
    train()
