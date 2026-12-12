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

## 📊 Results / Sonuçlar

**🇬🇧** Trained on a free GitHub Actions CPU runner (4 vCPU) in **64 minutes**, using a smaller
CPU-friendly configuration of the same architecture: 256-dim embeddings, 4 heads, 4 layers,
128-character context, batch 32, AdamW at `1e-3`, 5,000 iterations, **3.23M parameters**.
The course configuration (384-dim, 6 layers, 256 context, ~10.8M parameters) is still the
default in `train.py` and needs a GPU.

**🇹🇷** Aynı mimarinin CPU dostu küçük bir konfigürasyonuyla, ücretsiz GitHub Actions CPU
sunucusunda (4 vCPU) **64 dakikada** eğitildi: 256 boyutlu embedding, 4 baş, 4 katman,
128 karakterlik bağlam, batch 32, `1e-3` ile AdamW, 5.000 iterasyon, **3,23M parametre**.
Ders konfigürasyonu (384 boyut, 6 katman, 256 bağlam, ~10,8M parametre) `train.py`'de hâlâ
varsayılandır ve GPU gerektirir.

| Iteration / İterasyon | Train loss / Eğitim kaybı | Test loss / Test kaybı |
| ---: | ---: | ---: |
| 0 | 4.172 | 4.169 |
| 1,000 | 1.526 | 1.717 |
| 2,000 | 1.353 | 1.559 |
| 3,000 | 1.276 | 1.515 |
| 4,500 | 1.195 | **1.497** |
| 4,999 | 1.175 | 1.503 |

**🇬🇧** Test loss falls from `ln(65) ≈ 4.17` (uniform guessing) to **1.50**. It stops improving
after ~4,000 iterations while train loss keeps falling, so the gap (1.18 vs 1.50) shows the model
starting to overfit; more iterations would not help without more regularization or data.

**🇹🇷** Test kaybı `ln(65) ≈ 4,17`'den (rastgele tahmin) **1,50**'ye iner. ~4.000. iterasyondan
sonra test kaybı iyileşmeyi bırakırken eğitim kaybı düşmeye devam eder; aradaki fark
(1,18 / 1,50) modelin ezberlemeye başladığını gösterir. Daha fazla düzenlileştirme ya da veri
olmadan daha uzun eğitim fayda sağlamaz.

Sample output (prompt `ROMEO:`, temperature 0.8) / Örnek çıktı:

```text
ROMEO:
Pray you, go alone, my lord, mine own counterr'd;
And make him the like scarce too much minded at life,
My mother; yet then be well they love to grant;
And look thee, to little faithful friends with all.
```

**🇬🇧** The model has learned the play format (speaker names in capitals, line breaks, verse
rhythm, archaic words), but not meaning — expected from a 3M-parameter character model.
Full log: `checkpoints/train_log.txt`, more samples: `checkpoints/samples.txt`.

**🇹🇷** Model oyun formatını (büyük harfli konuşmacı adları, satır yapısı, şiir ritmi, eski
kelimeler) öğrenmiş, ama anlamı öğrenmemiştir; 3M parametreli bir karakter modeli için
beklenen budur. Tam log: `checkpoints/train_log.txt`, diğer örnekler: `checkpoints/samples.txt`.

## 🚀 Usage / Kullanım

```bash
pip install -r requirements.txt
python generate.py          # chat with the trained checkpoint (checkpoints/model.pt) / eğitilmiş modelle konuş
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
