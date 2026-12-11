"""Interactive text generation from a trained checkpoint / Eğitilmiş modelden etkileşimli metin üretimi."""

import torch
from model import GPT
from dataset import CharacterTokenizer, read_text


def load_model(checkpoint_path: str = "checkpoints/model.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]

    # The tokenizer is rebuilt from the same text, so ids match training.
    # Tokenizer aynı metinden yeniden kurulur; böylece id'ler eğitimle aynı olur.
    tokenizer = CharacterTokenizer(read_text())

    model = GPT(
        vocab_size=config["vocab_size"],
        embedding_dim=config["embedding_dim"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        block_size=config["block_size"],
        dropout=0.0
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, tokenizer, device


@torch.no_grad()
def generate(model, tokenizer, device, prompt: str, max_tokens: int = 500, temperature: float = 0.8):
    input_ids = torch.tensor(tokenizer.encode(prompt), dtype=torch.long, device=device).unsqueeze(0)
    output_ids = model.generate(input_ids, max_new_tokens=max_tokens, temperature=temperature)
    return tokenizer.decode(output_ids[0])


if __name__ == "__main__":
    model, tokenizer, device = load_model()
    while True:
        try:
            prompt = input("\nYour Prompt: ")
            if prompt.lower() in ["exit", "quit", "q"]:
                print("Goodbye!")
                break
            if not prompt:
                continue
            print(generate(model, tokenizer, device, prompt, max_tokens=500, temperature=0.8))
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
