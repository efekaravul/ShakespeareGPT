# 🎭 ShakespeareGPT

A character-level, decoder-only GPT written from scratch in PyTorch and trained on the
Tiny Shakespeare corpus (~1.1M characters). It was built in the final lesson of the
[Applied Deep Learning & Generative AI](https://github.com/efekaravul/Applied-Deep-Learning-And-Generative-AI)
course.

PyTorch ile sıfırdan yazılmış, karakter seviyesinde, yalnızca decoder'dan oluşan bir GPT;
Tiny Shakespeare metni (~1,1M karakter) üzerinde eğitilir. Eğitimin son dersinde tasarlandı.

---

## 📂 Files / Dosyalar

| File | 🇬🇧 English | 🇹🇷 Türkçe |
| --- | --- | --- |
| `dataset.py` | Downloads the text, builds the character tokenizer (65 symbols), makes a sequential 90/10 split and samples random `(x, y)` windows where `y` is `x` shifted by one character. | Metni indirir, karakter tokenizer'ını (65 sembol) kurar, sıralı 90/10 bölme yapar ve `y`'nin `x`'in bir karakter kaydırılmış hali olduğu rastgele `(x, y)` pencereleri üretir. |
| `model.py` | Token + position embeddings, Pre-LN transformer blocks (masked multi-head self-attention + GELU MLP, residual connections), final LayerNorm and a vocabulary projection. `generate()` samples with temperature and `torch.multinomial`. | Token + pozisyon embedding'leri, Pre-LN transformer blokları (maskeli çok başlı self-attention + GELU MLP, residual bağlantılar), son LayerNorm ve sözlük projeksiyonu. `generate()` sıcaklık ve `torch.multinomial` ile örnekler. |
| `train.py` | AdamW, linear warmup, gradient clipping, periodic train/test loss estimates and text samples; saves `checkpoints/model.pt` and `checkpoints/training_log.json`. Every hyperparameter can be overridden by an environment variable. | AdamW, doğrusal ısınma, gradyan kırpma, periyodik eğitim/test kaybı tahmini ve metin örnekleri; `checkpoints/model.pt` ve `checkpoints/training_log.json` kaydeder. Her hiperparametre bir ortam değişkeniyle değiştirilebilir. |
| `generate.py` | Loads the checkpoint and generates text from your prompt in an interactive loop. | Checkpoint'i yükler ve etkileşimli döngüde verdiğin başlangıç metninden devam eden metin üretir. |
| `.github/workflows/train.yml` | Trains the model on a free GitHub Actions CPU runner, so no local hardware is used. | Modeli ücretsiz GitHub Actions CPU sunucusunda eğitir; yerel donanım kullanılmaz. |

## 🧠 How it works / Nasıl çalışır

**🇬🇧** Every character is a token. The model sees up to `block_size` previous characters and
predicts the next one. A boolean upper-triangular mask stops each position from attending to
the future, so a single forward pass gives `block_size` next-character predictions at once and
the cross-entropy loss is averaged over all of them. At an untrained start the loss is about
`ln(65) ≈ 4.17` (a uniform guess over 65 characters).

**🇹🇷** Her karakter bir token'dır. Model en fazla `block_size` önceki karakteri görür ve
sonrakini tahmin eder. Boolean üst üçgen maske her pozisyonun geleceğe bakmasını engeller;
böylece tek bir ileri geçiş aynı anda `block_size` tane sonraki-karakter tahmini üretir ve
çapraz entropi kaybı hepsinin ortalamasıdır. Eğitilmemiş başlangıçta kayıp yaklaşık
`ln(65) ≈ 4,17`'dir (65 karakter üzerinde düzgün dağılımlı tahmin).

## 🚀 Usage / Kullanım

```bash
pip install -r requirements.txt
python generate.py          # chat with the trained checkpoint / eğitilmiş modelle konuş
python train.py             # full course config, GPU recommended / tam ders konfigürasyonu, GPU önerilir
```

A smaller CPU run / Daha küçük bir CPU eğitimi (PowerShell):

```powershell
$env:EMBEDDING_DIM=256; $env:NUM_HEADS=4; $env:NUM_LAYERS=4; $env:BLOCK_SIZE=128; $env:BATCH_SIZE=32; $env:LEARNING_RATE="1e-3"; python train.py
```

## 🛠️ Fixes made before training / Eğitimden önce yapılan düzeltmeler

**🇬🇧** The lesson code did not run end to end; these bugs were fixed:

- `train.py` — `_, loss = model(x, y),` had a trailing comma, so the result was a one-element tuple and unpacking failed in the first evaluation.
- `train.py` — `model.state.dict()` → `model.state_dict()`; `model.generate()` was called without `max_new_tokens`.
- `generate.py` — `CharacterTokenizer()` was built without the text, `generate()` used a non-existent `max_length` argument, and the generated text was never printed.
- `dataset.py` — `decode()` returned a list of characters instead of a string.
- `model.py` — `_init_weights` was defined but never applied (and would have crashed on `nn.Embedding.bias`); a debug `print` ran on every forward pass.

**🇹🇷** Ders kodu baştan sona çalışmıyordu; şu hatalar düzeltildi:

- `train.py` — `_, loss = model(x, y),` satırındaki fazladan virgül sonucu tek elemanlı bir tuple'a çeviriyordu; ilk değerlendirmede açma (unpacking) hatası veriyordu.
- `train.py` — `model.state.dict()` → `model.state_dict()`; `model.generate()` `max_new_tokens` verilmeden çağrılıyordu.
- `generate.py` — `CharacterTokenizer()` metin verilmeden kuruluyordu, `generate()` var olmayan `max_length` argümanını kullanıyordu ve üretilen metin hiç yazdırılmıyordu.
- `dataset.py` — `decode()` string yerine karakter listesi döndürüyordu.
- `model.py` — `_init_weights` tanımlıydı ama hiç uygulanmıyordu (uygulansa `nn.Embedding.bias` yüzünden çökecekti); her ileri geçişte bir debug `print` çalışıyordu.
