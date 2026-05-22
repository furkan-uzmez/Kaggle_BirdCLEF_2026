# BirdCLEF 2026 — Proje Durumu

> Son güncelleme: 2026-05-23 (Task 1 tamamlandı)

## Genel Bakış

| Alan | Durum |
|---|---|
| Yarışma | BirdCLEF+ 2026 (Kaggle) — 234 kuş türü ses sınıflandırma |
| Metrik | Macro ROC-AUC (empty-class skip) |
| Deadline | Kaggle zaman çizelgesine bağlı |
| Faz | Implementasyon başladı (Task 1 tamamlandı) |

## Mevcut Dosya Yapısı

```
Kaggle_BirdCLEF_2026/
├── .python-version              # Python 3.11 (uv tarafından kullanılır)
├── pyproject.toml               # birdclef2026 paket metadata + dependency'ler
├── uv.lock                      # Kilitlenmiş dependency dosyası
├── src/birdclef2026/
│   └── __init__.py              # v0.1.0
├── artifacts/
│   └── .gitkeep                 # Model checkpoint dizini (boş sentinel)
├── main.ipynb                   # Keşifsel notebook (İngilizceye çevrildi, hatalar düzeltildi)
├── birdclef-2026/               # Kaggle veri dizini (gitignored)
│   ├── train.csv                # 35,549 satır, 15 sütun
│   ├── taxonomy.csv             # 234 satır (tür listesi)
│   ├── train_soundscapes_labels.csv  # 1,478 etiketli 5sn pencere
│   ├── sample_submission.csv    # row_id + 234 tür sütunu
│   ├── train_audio/             # Kuş ses klipleri
│   ├── train_soundscapes/       # Soundscape .ogg dosyaları
│   └── test_soundscapes/        # Test verileri
├── .agent/rules/                # 8 kural modülü (yarışma, veri, submission, ...)
├── .agent/skills/               # 10+ proje skill (TDD, git CI, kaggle asset, ...)
├── kaggle_competation_info/     # overview.md, data.md, rules.md, all_pages.md
├── research/                    # 4 Türkçe araştırma notu (ses derin öğrenme)
├── planning_superpowers/        # PLAN dosyası (implementasyon planı)
├── graphify-out/                # Graphify bilgi grafiği çıktısı
├── .omx/                        # Codex session state
└── .gitignore
```

## Implementasyon Planı — 15 Task

Kaynak: `planning_superpowers/2026-05-22-birdclef-modular-baseline-pipeline.md`

Hedef: `main.ipynb`'deki keşifsel kodu test edilmiş, modüler bir Python paketi (`src/birdclef2026/`) haline getirmek.

| # | Task | Durum | Çıktı Dosyaları |
|---|---|---|---|
| 1 | Initialize uv Python Project Metadata | ✅ Tamamlandı | `.python-version`, `pyproject.toml`, `src/birdclef2026/__init__.py`, `artifacts/.gitkeep`, `uv.lock` |
| 2 | Add Configuration and Path Resolution | ❌ Yapılmadı | `config.py`, `paths.py`, `configs/baseline.yaml`, `tests/test_data_contract.py` |
| 3 | Encode Data Contract and Submission Column Rules | ❌ Yapılmadı | `data_contract.py`, `tests/test_data_contract.py` güncelleme |
| 4 | Add Reproducible EDA Report | ❌ Yapılmadı | `eda.py`, `scripts/run_eda.py`, `tests/test_eda.py` |
| 5 | Add Audio Loading and Mel-Spectrogram Utilities | ❌ Yapılmadı | `audio.py`, `tests/test_audio.py`, `tests/fixtures/audio.py` |
| 6 | Add Label Encoding (Train + Soundscape) | ❌ Yapılmadı | `labels.py`, `tests/test_labels.py` |
| 7 | Add Deterministic Split and Seed Helpers | ❌ Yapılmadı | `seed.py`, `split.py`, `tests/test_split.py` |
| 8 | Add PyTorch Dataset Classes | ❌ Yapılmadı | `dataset.py`, `tests/test_dataset.py` |
| 9 | Add Model and Loss Module | ❌ Yapılmadı | `model.py`, `tests/test_model.py` |
| 10 | Add Competition-Like Macro ROC-AUC Metric | ❌ Yapılmadı | `metrics.py`, `tests/test_metrics.py` |
| 11 | Add Training Loop and Smoke Training Script | ❌ Yapılmadı | `train.py`, `scripts/smoke_train.py` |
| 12 | Add Inference and Submission Writer | ❌ Yapılmadı | `infer.py`, `tests/test_infer.py` |
| 13 | Add CLI Entrypoints | ❌ Yapılmadı | `cli.py` |
| 14 | Add Modular Notebook Script | ❌ Yapılmadı | `notebooks/birdclef_2026_modular_baseline.py` |
| 15 | Run Full Quality Gate | ❌ Yapılmadı | ruff + pytest + smoke train + inference doğrulama |

## İlerleme Özeti

- Tamamlanan task: **1 / 15** (Task 1: uv proje metadata)
- Aktif task: **Yok**
- Sonraki task: **Task 2 — Add Configuration and Path Resolution**
- Git commit sayısı: **1** (`18f997e` — chore: initialize birdclef2026 uv package metadata)

## Önceki Session'larda Yapılanlar

1. `main.ipynb` İngilizceye çevrildi (markdown, yorumlar, docstring'ler)
2. `audio-deep-learning-english` skill'i düzenlendi (Jupyter test sonrası hata düzeltme)
3. `main.ipynb` kodları kontrol edilip çalışır hale getirildi (merge KeyError vb. fix)
4. `.agent/rules/` oluşturuldu — 8 kural modülü (yarışma kuralları)
5. `.agent/skills/` oluşturuldu — 10+ proje skill
6. PLAN dosyası hazırlandı (15 task'lık modüler pipeline implementasyon planı)
7. Kaggle yarışma bilgileri `kaggle_competation_info/` altına kaydedildi
8. 4 araştırma notu yazıldı (`research/`) — ses derin öğrenmesi stratejileri
9. Graphify bilgi grafiği oluşturuldu

## Teknik Stack (Planlanan)

- Python 3.11, uv paket yöneticisi
- PyTorch + torchaudio + timm (EfficientNet-B0)
- numpy, pandas, scikit-learn
- pytest, ruff, mypy
- MLflow (opsiyonel lokal tracking)
- Kaggle CPU inference (90 dk limit, internet kapalı)

## Notlar

- Tüm task'lar TDD yaklaşımı kullanıyor (önce test, sonra implementasyon)
- Her task sonunda git commit yapılması planlanıyor
- Yarışma kuralları `.agent/rules/` altında modüler olarak tanımlı
- Veri dizini `birdclef-2026/` gitignored
