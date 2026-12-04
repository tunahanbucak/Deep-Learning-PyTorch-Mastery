# 🧠 PyTorch & Derin Öğrenme (Deep Learning) Uçtan Uca Rehber

Bu depo, **Derin Öğrenme (Deep Learning)** teorisini ve **PyTorch** kütüphanesini sıfırdan ileri seviyeye kadar adım adım, detaylı açıklamalar ve uygulama kodları ile öğrenmek amacıyla hazırlanmış kapsamlı bir eğitim ve çalışma alanıdır.

Proje, hem matematiği ve arka plandaki algoritmaları (**Teorik Katman**) hem de kodlama ve mimari tasarım yeteneklerini (**Pratik Katman**) kapsayan **çift katmanlı (Dual-Layer)** bir öğrenme yaklaşımına sahiptir.

---

## 🏗️ Proje Mimarisi ve Katmanlar

```
📁 DeepLearningNotebooks
├── 📄 README.md                                  # Canlı Proje Yol Haritası ve İndeks
├── 📁 Derin Öğrenme Notlar/
│   └── 📄 0-Derin_Ogrenme_Teori_Master_Rehberi.md # 23 Teorik PDF'in Master Özeti & Matematiği
└── 📓 Jupyter Notebooks (01 - 16)               # Adım Adım PyTorch Kodlama & Uygulamalar
```

---

## 📌 İçindekiler ve Modül Durumu

### 📘 Katman 1: Teorik Master Rehber
- 📖 [**Derin Öğrenme Teori Master Rehberi**](./Derin%20Öğrenme%20Notlar/0-Derin_Ogrenme_Teori_Master_Rehberi.md)
  > Perceptron, Aktivasyon Fonksiyonları, Backpropagation (Geri Yayılım), Vanishing Gradient, Kayıp (Loss) Fonksiyonları, Optimizasyon Algoritmaları (SGD, Adam), Düzenlileştirme (Dropout, L1/L2) ve Normalizasyon (BatchNorm, LayerNorm) teorilerini içerir.

---

### 💻 Katman 2: PyTorch Pratik Notebook'ları

| Durum | Modül / Dosya | Kapsanan Konular & İçerik |
| :---: | :--- | :--- |
| ✅ | [**01-PyTorchFundamentals.ipynb**](./01-PyTorchFundamentals.ipynb) | Tenzör nedir? Skalar, Vektör, Matris, Tenzör boyutları (`ndim`, `shape`), veri tipleri (`dtype`), `item()` ve NumPy entegrasyonu. |
| ✅ | [**02-PyTorchOperations.ipynb**](./02-PyTorchOperations.ipynb) | Rastgele tenzör üretimi (`rand`), sıfır/bir tenzörleri (`zeros`, `ones`), sayı aralıkları (`arange`), Görsel formatı `(C, H, W)` ve eleman bazlı matris matematiği. |
| ✅ | [**03-PyTorchMatrixMultiplication.ipynb**](./03-PyTorchMatrixMultiplication.ipynb) | Eleman bazlı çarpım (`*`) vs Matris Çarpımı (`@` / `matmul`), iç boyut uyumu kuralı, Transpoz alımı (`.T`) ve Doğrusal Model Denklemi ($Y = XW^T + b$). |
| ✅ | [**04-PyTorchAggregationManipulation.ipynb**](./04-PyTorchAggregationManipulation.ipynb) | Min/Max/Sum/Mean istatistikleri (float32 kuralı), `argmax()`, `reshape`, `view` (bellek paylaşımı), `squeeze`, `unsqueeze(1)` ve `permute` ile kanal ekseni sıralama. |
| ✅ | [**05-PyTorchDeviceSettings.ipynb**](./05-PyTorchDeviceSettings.ipynb) | Donanım ivmelendirme (CUDA / Apple Silicon MPS), `tensor.to(device)`, cihaz uyuşmazlığı hataları ve MPS/CUDA'dan NumPy'a geçerken `.cpu().numpy()` kuralı. |
| ✅ | [**06-PyTorchTrainingSteps.ipynb**](./06-PyTorchTrainingSteps.ipynb) | Custom `nn.Module` Doğrusal Regresyon modeli, `requires_grad=True`, `inference_mode()`, `MSELoss()`, `SGD()` ve PyTorch'un 5 Adımlı Standart Eğitim Döngüsü. |
| ✅ | [**07-PyTorchTrainingStructural.ipynb**](./07-PyTorchTrainingStructural.ipynb) | Dahili `nn.Linear(in_features, out_features)` kullanımı, `dtype=torch.float32` zorunluluğu, 2D `(batch_size, in_features)` boyut hazırlığı (`.unsqueeze(1)`), kayıp takibi ve görselleştirme. |
| ✅ | [**08-LinearVsNonLinear.ipynb**](./08-LinearVsNonLinear.ipynb) | İkili Sınıflandırma (Binary Classification), Logits -> Sigmoid -> Pred Labels dönüşüm zinciri, `nn.BCEWithLogitsLoss`, manuel Accuracy metriği ve Doğrusal Karar Sınırı (Decision Boundary) çizimi. |
| ✅ | [**08-HomeworkSeismic.ipynb**](./08-HomeworkSeismic.ipynb) | **Ödev & Lab:** Sismik Aktivite Sınıflandırması. Doğrusal modelin çöküşü (Test Acc: %47.50) vs `nn.ReLU()` Non-Linear modelin zaferi (Test Acc: %100.00) ve Karar Sınırı kıyaslaması. |
| ✅ | [**09-MultiClassClassification.ipynb**](./09-MultiClassClassification.ipynb) | Çoklu Sınıflandırma (Multi-Class), Iris Veri Seti, Logits -> Softmax -> Argmax zinciri, `nn.CrossEntropyLoss`, `torchmetrics` Confusion Matrix ve Model Kaydetme/Yükleme (`.pth`). |
| ✅ | [**HomeworkMultiClassClassification.ipynb**](./HomeworkMultiClassClassification.ipynb) | **Ödev & Lab:** Palmer Penguins Çoklu Sınıflandırma. Eksik veri (`NaN`) yönetimi, `LabelEncoder`, `StandardScaler` vaka analizi (%43'ten %100'e başarı sıçraması), Confusion Matrix ve Canlı Tahmin (Inference). |
| ✅ | [**Homework-GlassClassification.ipynb**](./Homework-GlassClassification.ipynb) | **Ödev & Lab:** Cam Türü Sınıflandırması. Dengesiz veri analizi, `StandardScaler`, Dropout/L2 ve çoklu sınıflandırma (%69.77 Test Doğruluğu). |
| ✅ | [**Homework-WheatSeedsClassification.ipynb**](./Homework-WheatSeedsClassification.ipynb) | **Ödev & Lab:** Buğday Tohumu Sınıflandırması (%85.71 Test Doğruluğu, model serileştirme ve FastAPI web servisi entegrasyonu). |
| ✅ | [**10-IntroToComputerVision.ipynb**](./10-IntroToComputerVision.ipynb) | **Bilgisayarlı Görüye Giriş:** CIFAR-10 veri seti, Torchvision Transforms, DataLoader, Model 0 (Linear) vs Model 1 (Non-Linear) vs Model 2 (TinyVGG CNN) karşılaştırması ve görsel test tahminleri. |
| ✅ | [**11-CNNDeepDive.ipynb**](./11-CNNDeepDive.ipynb) | **CNN Derinlemesine İnceleme:** 4D tensör anatomisi `[B, C, H, W]`, `nn.Conv2d` parametreleri, uzamsal boyut formülü ($O = \lfloor\frac{W-K+2P}{S}\rfloor + 1$), `nn.MaxPool2d` ve `hidden_units * 8 * 8` sınıflandırıcı bağlantısı. |
| ✅ | [**12-Desert101.ipynb**](./12-Desert101.ipynb) | **Özel Veri Seti (Custom Dataset) & CNN:** Food-101 (Desert101), `ImageFolder`, `torchinfo` model özeti, modüler `train_step`/`test_step`, tekil görsel çıkarımı (`inference`) ve Veri Artırma (Data Augmentation) deneyi (Model 0: %35.34 -> Model 1 Zirve: %51.76). |
| ✅ | [**13-TensorboardExample.ipynb**](./13-TensorboardExample.ipynb) | **Deney Takibi (Experiment Tracking) & Modüler PyTorch:** `SummaryWriter`, `add_scalars`, `add_graph`, PyCharm modüler fonksiyon yapısı (`create_dataloaders`, `train`) ve hiperparametre kıyaslaması (`hidden_units=10` vs `32`). |
| ✅ | [**14-TransferLearningImageWoof.ipynb**](./14-TransferLearningImageWoof.ipynb) | **Transfer Learning (Transfer Öğrenme):** `EfficientNet_B0` (`weights.transforms()`), Feature Extraction (`requires_grad=False`), `model.classifier` uyarlaması (`12,810` eğitilebilir parametre) ve 10 köpek ırkında (`ImageWoof200`) **%89.79 Test Doğruluğu**. |
| ✅ | [**HomeworkTransferLearning.ipynb**](./HomeworkTransferLearning.ipynb) | **Ödev & Lab (`ResNet50` Transfer Learning):** `Desert101` tatlı veri setinde sıfırdan `TinyVGG` (%35.34 son / %51.76 zirve) ile 50 katmanlı `ResNet50` (`model.fc`, `8,196` parametre, **%85.02 Test**) ve `ResNet50_V2` (`MPS` GPU + `Dropout(0.3)` + `Augmentation`, **%88.14 Test Doğruluğu**) kıyaslaması. |
| ✅ | [**15-VisionTransformer-Desert101.ipynb**](./15-VisionTransformer-Desert101.ipynb) | **Vision Transformer (ViT) — Desert101:** Google *"An Image is Worth 16x16 Words"* makalesinin sıfırdan PyTorch uygulaması (`PatchEmbedding`, `Class Token`, `Position Embedding`, `Multi-Head Attention`, `MLPBlock`) vs hazır `vit_b_16` (`model.heads`, **%90.71 Test Doğruluğu**). |
| ✅ | [**15-VisionTransformer-Caltech101.ipynb**](./15-VisionTransformer-Caltech101.ipynb) | **Vision Transformer (ViT) — Caltech101 (101 Sınıf):** 101 nesne sınıfında sıfırdan `ViT` (%10.03) vs önceden eğitilmiş `vit_b_16` Transfer Learning (5 Epoch: **%94.32 Test / %97.78 Eğitim Doğruluğu**). |
| ✅ | [**Homework-ResNetFromScratch.ipynb**](./Homework-ResNetFromScratch.ipynb) | **Makale Uygulaması (Ödev 6 — ResNet-20):** He et al. (2015) *Deep Residual Learning* makalesinin sıfırdan PyTorch uygulaması (`ResidualBlock`, `Skip Connection`, Option B $1\times 1$ shortcut, `272,474` parametre, `Adam` 10 epoch). CIFAR-10'da **%80.70 Test / %82.39 Eğitim Doğruluğu** (TinyVGG %43.48'e karşı). |
| 🔄 | **16 - ShakespeareGPT (Decoder-Only LLM)** | *(İşlenecek)* Tokenizer, Embedding, Causal Self-Attention, Temperature ve sıfırdan GPT metin üretimi. |

---

## ⚡ PyTorch 5-Adımlı Eğitim Döngüsü (Hızlı Referans)

PyTorch'taki her model eğitimi aşağıdaki standart 5 adımı takip eder:

```python
# 1. Modeli Eğitim Moduna Al
model.train()

# 2. İleri Yayılım (Forward Pass)
y_pred = model(X_train)

# 3. Kayıp Hesaplama (Loss Calculation)
loss = loss_fn(y_pred, y_train)

# 4. Gradyanları Sıfırla (Zero Gradients)
optimizer.zero_grad()

# 5. Geri Yayılım & Parametre Güncelleme (Backward Pass & Step)
loss.backward()
optimizer.step()
```

---

## 🛠️ Kurulum ve Çalıştırma Ortamı

1. **Gerekli Kütüphaneler:**
   ```bash
   pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn jupyter
   ```
2. **Apple Silicon (M1/M2/M3/M4) veya CUDA Kontrolü:**
   ```python
   import torch
   device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
   print(f"Aktif Cihaz: {device}")
   ```

---

## 🎯 Hedef ve Yol Haritası
Bu depo, Atıl Samancıoğlu'nun Derin Öğrenme eğitimi ve sektör standartlarındaki PyTorch pratikleri doğrultusunda hazırlanmaktadır. Amacımız, **Uçtan Uca Yapay Zeka Uygulamaları & Full-Stack AI Engineer** yetkinliğine ulaşmaktır.
