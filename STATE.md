# BirdCLEF 2026 — Proje Durumu

> Son güncelleme: 2026-05-23 (Kaggle inference-only notebook oluşturuldu: `notebooks/kaggle_inference.py`)

## Genel Bakış

| Alan | Durum |
|---|---|
| Yarışma | BirdCLEF+ 2026 (Kaggle) — 234 kuş türü ses sınıflandırma |
| Metrik | Macro ROC-AUC (empty-class skip) |
| Deadline | Kaggle zaman çizelgesine bağlı |
| Faz | Task 18 Kaggle offline notebook dry run Kaggle ortamı/test soundscape mount bekliyor |

## Mevcut Dosya Yapısı

```
Kaggle_BirdCLEF_2026/
├── .python-version              # Python 3.11 (uv tarafından kullanılır)
├── pyproject.toml               # birdclef2026 paket metadata + dependency'ler
├── uv.lock                      # Kilitlenmiş dependency dosyası
├── src/birdclef2026/
│   ├── __init__.py              # v0.1.0
│   ├── audio.py                 # mono, crop/pad, load_waveform, waveform_to_logmel
│   ├── cli.py                   # birdclef2026 smoke-train/train/infer CLI entrypoint
│   ├── config.py                # AudioConfig, TrainConfig, InferenceConfig dataclass'ları
│   ├── data_contract.py         # CSV schema, taxonomy order, row_id parsing
│   ├── eda.py                   # class_distribution_summary, collection_distribution,
│   │                            # soundscape_label_density, sample_audio_metadata, write_eda_report
│   ├── dataset.py               # TrainAudioDataset, SoundscapeWindowDataset, load_soundscape_window
│   ├── labels.py                # make_label_index, encode_primary_label, encode_multilabel
│   ├── metrics.py               # macro_roc_auc_skip_empty (empty/no-negative sınıfları skip)
│   ├── infer.py                 # build_submission_frame, infer_submission submission.csv yazımı
│   ├── model.py                 # BirdCLEFModel timm backbone + FocalLoss
│   ├── train.py                 # train_one_epoch, validate, run_training checkpoint akışı
│   ├── seed.py                  # set_reproducibility(seed, deterministic)
│   ├── split.py                 # singleton-safe deterministic stratified validation split
│   └── paths.py                 # project_root_from_file(), resolve_data_dir()
├── configs/
│   └── baseline.yaml            # Varsayılan config (dataclass default'larıyla uyumlu)
├── tests/
│   ├── __init__.py              # tests.fixtures import path için package sentinel
│   ├── fixtures/
│   │   ├── __init__.py          # fixture package sentinel
│   │   └── audio.py             # deterministic sine_wave fixture
│   ├── test_data_contract.py    # 8 test: config defaults + path resolution + data contract
│   ├── test_audio.py            # 4 test: mono, crop/pad, log-mel tensor contract
│   ├── test_eda.py              # 3 test: class distribution + label density + collection
│   ├── test_labels.py           # 4 test: single-label + semicolon multi-label encoding
│   ├── test_split.py            # 3 test: singleton-safe split, reproducibility, seed control
│   ├── test_dataset.py          # 2 test: train clip + soundscape window Dataset tensor contract
│   ├── test_metrics.py          # 2 test: competition-like macro ROC-AUC edge cases
│   ├── test_infer.py            # 2 test: submission schema + probability shape guard
│   ├── test_model.py            # 2 test: focal loss scalar + model logits shape
│   └── test_train.py            # 2 test: training loop param update + validation metrics
├── scripts/
│   ├── run_eda.py               # EDA rapor üretici (reports/eda/ çıktısı)
│   └── smoke_train.py           # Task 11 smoke training entrypoint
├── notebooks/
│   ├── birdclef_2026_modular_baseline.py  # Jupytext-style modular notebook script
│   ├── kaggle_inference.py                # Kaggle inference-only notebook (218 satır)
│   └── kaggle_inference.ipynb             # Kaggle inference notebook (.ipynb format)
├── reports/
│   └── eda/                     # EDA rapor dizini (üretilen çıktılar gitignored)
│       ├── .gitkeep
│       └── figures/
│           └── .gitkeep
├── artifacts/
│   ├── .gitkeep                 # Model checkpoint dizini sentinel
│   └── checkpoints/
│       └── baseline.pt          # Task 16 real baseline checkpoint (gitignored artifact)
├── commit_history/
│   └── 2026-05-23-task2-config-path-resolution.md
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

## Implementasyon Planı — 16 Task

Kaynak: `planning_superpowers/2026-05-22-birdclef-modular-baseline-pipeline.md`

Hedef: `main.ipynb`'deki keşifsel kodu test edilmiş, modüler bir Python paketi (`src/birdclef2026/`) haline getirmek.

| # | Task | Durum | Çıktı Dosyaları |
|---|---|---|---|
| 1 | Initialize uv Python Project Metadata | ✅ Tamamlandı | `.python-version`, `pyproject.toml`, `src/birdclef2026/__init__.py`, `artifacts/.gitkeep`, `uv.lock` |
| 2 | Add Configuration and Path Resolution | ✅ Tamamlandı | `config.py`, `paths.py`, `configs/baseline.yaml`, `tests/test_data_contract.py` |
| 3 | Encode Data Contract and Submission Column Rules | ✅ Tamamlandı | `data_contract.py`, `tests/test_data_contract.py` güncelleme |
| 4 | Add Reproducible EDA Report | ✅ Tamamlandı | `eda.py`, `scripts/run_eda.py`, `tests/test_eda.py`, `reports/eda/` |
| 5 | Add Audio Loading and Mel-Spectrogram Utilities | ✅ Tamamlandı | `audio.py`, `tests/test_audio.py`, `tests/fixtures/audio.py`, `tests/__init__.py`, `tests/fixtures/__init__.py` |
| 6 | Add Label Encoding (Train + Soundscape) | ✅ Tamamlandı | `labels.py`, `tests/test_labels.py` |
| 7 | Add Deterministic Split and Seed Helpers | ✅ Tamamlandı | `seed.py`, `split.py`, `tests/test_split.py` |
| 8 | Add PyTorch Dataset Classes | ✅ Tamamlandı | `dataset.py`, `tests/test_dataset.py` |
| 9 | Add Model and Loss Module | ✅ Tamamlandı | `model.py`, `tests/test_model.py` |
| 10 | Add Competition-Like Macro ROC-AUC Metric | ✅ Tamamlandı | `metrics.py`, `tests/test_metrics.py` |
| 11 | Add Training Loop and Smoke Training Script | ✅ Tamamlandı | `train.py`, `scripts/smoke_train.py`, `tests/test_train.py`, `pyproject.toml`, `uv.lock` |
| 12 | Add Inference and Submission Writer | ✅ Tamamlandı | `infer.py`, `tests/test_infer.py` |
| 13 | Add CLI Entrypoints | ✅ Tamamlandı | `cli.py` |
| 14 | Add Modular Notebook Script | ✅ Tamamlandı | `notebooks/birdclef_2026_modular_baseline.py` |
| 15 | Run Full Quality Gate | ✅ Tamamlandı* | ruff + pytest + smoke train; public inference local sample olmadığı için skip |
| 16 | Train a Real Baseline Checkpoint | ✅ Tamamlandı | `artifacts/checkpoints/baseline.pt`; val_loss=0.0009175, val_auc=0.952657 |
| 17 | Run Submission Inference Smoke | ⚠️ Bloklandı | `birdclef-2026/test_soundscapes/` altında `.ogg` yok; `uv run birdclef2026 infer` sample row_id'deki dosya bulunamadığı için `submission.csv` üretemedi |
| 18 | Kaggle Offline Notebook Dry Run | ⚠️ Kısmi / Kaggle bekliyor | Notebook real `baseline.pt` checkpoint ile inference varsayılanına alındı; local `py_compile` + ruff geçti; gerçek Kaggle CPU/internet-off dry run test soundscape mount gerektiriyor |

## İlerleme Özeti

- Tamamlanan task: **16 / 19** (Task 1–16)
- Kısmi/bloklu task: **Task 17–18** — local `test_soundscapes` `.ogg` yok; gerçek inference/notebook dry run Kaggle mount gerektiriyor
- Yeni eklenen: **Kaggle inference-only notebook** (`notebooks/kaggle_inference.py`, 218 satır) — model checkpoint'i Kaggle dataset olarak yüklenip inference yapan standalone notebook
- Sonraki adım: **Model checkpoint'i Kaggle'a dataset olarak yükle, `kaggle_inference.py`'yi Kaggle Notebook'a çevir ve submit et**
- Git commit: Bu oturumda commit yapılmadı; aktif branch `feature/no-ref_FK_label-encoders`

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
10. Task 1 tamamlandı — uv proje metadata, pyproject.toml, __init__.py, uv.lock
11. Task 2 tamamlandı — config.py, paths.py, configs/baseline.yaml, tests/test_data_contract.py
12. Task 3 tamamlandı — data_contract.py (ParsedRowId, class_columns_from_taxonomy, validate_sample_submission_columns, parse_row_id) + 4 yeni test
13. Task 4 tamamlandı — eda.py (class_distribution_summary, collection_distribution, soundscape_label_density, sample_audio_metadata, write_eda_report) + tests/test_eda.py (3 test) + scripts/run_eda.py + reports/eda/ yapısı. torchaudio.info API kaldırıldığı için ffprobe (subprocess) kullanıldı.
14. Task 5 tamamlandı — audio.py (mono, crop_or_pad, load_waveform, waveform_to_logmel) + tests/fixtures/audio.py deterministic sine_wave fixture + tests/test_audio.py (4 test). TDD red/green, ruff check ve ruff format doğrulandı; commit adımı kullanıcı açıkça istemediği için atlandı.
15. Task 6 tamamlandı — labels.py (make_label_index, encode_primary_label, encode_multilabel) + tests/test_labels.py (4 test). TDD red/green, focused pytest ve ruff doğrulandı; Task 5'ten kalan sentinel dosyalarla birlikte tek commit olarak hazırlanıyor.
16. Task 7 tamamlandı — seed.py (Python/NumPy/PyTorch seed kontrolü) + split.py (singleton label'ları train'de tutan stratified split) + tests/test_split.py (3 test). TDD red/green, focused pytest, full pytest ve task-scoped ruff check doğrulandı; commit adımı kullanıcı açıkça istemediği için atlandı.
17. Task 8 tamamlandı — dataset.py (TrainAudioDataset, SoundscapeWindowDataset, load_soundscape_window) + tests/test_dataset.py (2 test). TDD red/green, train clip ve 5sn soundscape pencere tensor/label contract doğrulandı; full pytest 24/24 geçti. Full-project ruff eski notebook/EDA bulguları nedeniyle temiz değil, task-scoped ruff temiz; commit adımı kullanıcı açıkça istemediği için atlandı.
18. Task 9 tamamlandı — model.py (BirdCLEFModel timm spectrogram-as-image backbone + FocalLoss) + tests/test_model.py (2 test). TDD red/green doğrulandı; focused pytest 2/2, full pytest 26/26 ve task-scoped ruff check geçti; commit adımı kullanıcı açıkça istemediği için atlandı.
19. Task 10 tamamlandı — metrics.py (macro_roc_auc_skip_empty) + tests/test_metrics.py (2 test). TDD red/green doğrulandı; focused pytest 2/2, full pytest 28/28 ve task-scoped ruff check geçti. Graphify `graphify update .` ve `graphify export obsidian` ile güncellendi; skill sürüm uyarısı ve HTML viz node-limit uyarısı non-blocking.
20. Task 11 tamamlandı — train.py (train_one_epoch, validate, run_training checkpoint yazımı) + scripts/smoke_train.py + tests/test_train.py (2 test). TorchCodec dependency eklendi; smoke training CPU'da çalışıp `artifacts/checkpoints/smoke.pt` üretti, ardından geçici checkpoint temizlendi. Doğrulama: focused pytest 2/2, full pytest 30/30, task-scoped ruff check, smoke train exit 0.
21. Task 12 tamamlandı — infer.py (build_submission_frame, checkpoint yükleme, test_soundscapes 5sn segment inference, sigmoid probability, submission.csv yazımı) + tests/test_infer.py (2 test). TDD red/green doğrulandı; focused pytest 2/2, ilgili test subset'i 16/16 ve task-scoped ruff check geçti. Graphify `graphify update .` ve `graphify export obsidian` ile güncellendi; skill sürüm uyarısı ve HTML viz node-limit uyarısı non-blocking.
22. Task 13 tamamlandı — cli.py (`birdclef2026 smoke-train`, `birdclef2026 train`, `birdclef2026 infer`) argparse entrypoint'i eklendi. Doğrulama: `uv run birdclef2026 --help` exit 0 ve komut listesi göründü; `uv run birdclef2026 smoke-train` exit 0 ve `artifacts/checkpoints/smoke.pt` yazdı; task-scoped ruff/py_compile geçti. Geçici smoke checkpoint temizlendi. Graphify `graphify update .` ve `graphify export obsidian` ile güncellendi; skill sürüm uyarısı ve HTML viz node-limit uyarısı non-blocking.
23. Task 14 tamamlandı — `notebooks/birdclef_2026_modular_baseline.py` Jupytext-style notebook script'i eklendi. Notebook, production logic'i yeniden tanımlamadan paket modülleriyle data contract check, smoke training ve `submission.csv` üretimini orkestre ediyor. Doğrulama: `uv run python -m py_compile notebooks/birdclef_2026_modular_baseline.py` exit 0. Graphify `graphify update .` ve `graphify export obsidian` ile güncellendi; skill sürüm uyarısı ve HTML viz node-limit uyarısı non-blocking.
24. Task 15 kalite kapısı çalıştırıldı — `pyproject.toml` Ruff config'inde keşifsel `main.ipynb` exclude edildi; `scripts/run_eda.py`, `src/birdclef2026/eda.py`, `src/birdclef2026/infer.py`, `src/birdclef2026/paths.py` format/lint bulguları düzeltildi. Plan dosyasında Task 15 durumları güncellendi. Doğrulama: `uv run ruff format --check . && uv run ruff check .` exit 0; `uv run pytest` 32 passed; `uv run birdclef2026 smoke-train` exit 0 ve `artifacts/checkpoints/smoke.pt` üretti. `birdclef-2026/test_soundscapes/` altında public `.ogg` olmadığı ve default `artifacts/checkpoints/baseline.pt` bulunmadığı için local inference smoke pass/fail gate olarak uygulanmadı. Graphify `graphify update .` ve `graphify export obsidian` ile güncellendi; skill sürüm uyarısı ve HTML viz node-limit uyarısı non-blocking.
25. Task 16 tamamlandı — `uv run birdclef2026 train` exit 0 ile 3 epoch real baseline eğitildi ve `artifacts/checkpoints/baseline.pt` üretildi. Son metrikler: `val_loss=0.0009175249352572977`, `macro_auc=0.952656979360577`. Checkpoint payload doğrulandı: `model_state_dict`, `model_name`, `num_classes`, `class_columns`, `audio_config`, `metrics`; `num_classes == 234`, `len(class_columns) == 234`. Graphify `graphify update .` ve `graphify export obsidian` ile güncellendi; skill sürüm uyarısı ve HTML viz node-limit uyarısı non-blocking.
26. Task 17 denendi ancak lokal public test soundscape olmadığı için bloklandı — `find birdclef-2026/test_soundscapes -maxdepth 1 -name '*.ogg' -print` hiç `.ogg` döndürmedi. `uv run birdclef2026 infer` real `artifacts/checkpoints/baseline.pt` yükledikten sonra `birdclef-2026/test_soundscapes/BC2026_Test_0001_S05_20250227_010002.ogg` bulunamadığı için exit 1 verdi; bu nedenle `submission.csv` üretimi ve schema/probability validasyonu tamamlanamadı. Graphify `graphify update .` ve `graphify export obsidian` exit 0 ile çalıştı; skill sürüm uyarısı non-blocking.
27. Task 18 kısmi tamamlandı — `notebooks/birdclef_2026_modular_baseline.py` Kaggle scoring için default olarak `artifacts/checkpoints/baseline.pt` kullanan inference akışına çevrildi; smoke training yalnızca `BIRDCLEF_RUN_SMOKE_TRAIN=1` ile çalışıyor. Asset varlığı doğrulandı (`src/birdclef2026`, `configs/baseline.yaml`, `pyproject.toml`, `uv.lock`, `artifacts/checkpoints/baseline.pt`). Doğrulama: `uv run python -m py_compile notebooks/birdclef_2026_modular_baseline.py` ve `uv run ruff check notebooks/birdclef_2026_modular_baseline.py` exit 0. Gerçek Kaggle CPU/internet-off dry run, local test `.ogg` olmadığı için Kaggle ortamında yapılmalı.
28. Kaggle inference-only notebook oluşturuldu — `notebooks/kaggle_inference.py` (218 satır) standalone inference notebook'u eklendi. Notebook, Kaggle data path'lerini (`/kaggle/input/birdclef-2026`, `/kaggle/input/birdclef2026-baseline-checkpoint/baseline.pt`) kullanıyor; tüm helper fonksiyonlar (mono, crop_or_pad, waveform_to_logmel, parse_row_id), model tanımı (BirdCLEFModel) ve inference loop inline olarak tanımlı. Doğrulama: `uv run ruff check notebooks/kaggle_inference.py` ve `uv run python -m py_compile notebooks/kaggle_inference.py` exit 0. Kullanım: model checkpoint'i Kaggle dataset olarak yükle, notebook'u Kaggle'a kopyala ve submit et.
29. Kaggle inference notebook .ipynb formatına çevrildi — `notebooks/kaggle_inference.ipynb` oluşturuldu. Jupyter Notebook formatında 11 hücre (6 code, 5 markdown). Kaggle'a doğrudan yüklenebilir.
30. Kaggle inference notebook'a TEST_DIR değişkeni eklendi — `TEST_DIR = DATA_DIR / "test_soundscapes"` tanımlandı ve inference loop'ta kullanıldı. Her iki format da güncellendi (.py ve .ipynb). Doğrulama: `uv run python -m py_compile` ve `uv run ruff check` exit 0.
31. Kaggle inference notebook mantığı değiştirildi — sample_submission.csv'den row_id okuma yerine, test_soundscapes klasöründeki .ogg dosyalarını listeleyip her dosya için 12 satır (5sn segment) oluşturuyor. row_id formatı: `{audio_path.stem}_{end_time}`. parse_row_id fonksiyonu kaldırıldı. Her iki format da güncellendi (.py 220 satır, .ipynb 328 satır). Doğrulama: `uv run ruff check` ve `uv run python -m py_compile` exit 0.
32. Kaggle model path ve model architecture düzeltildi — Kaggle model path `/kaggle/input/models/furkanzmez/birdclef-2026-efficientnet-b0/pytorch/default/1/baseline.pt` olarak güncellendi. Model tanımı eğitim sırasındaki ile eşleştirildi: `num_classes=0`, `in_chans=3`, ayrı `classifier` layer, grayscale→RGB dönüşümü. Her iki format da güncellendi (.py 234 satır, .ipynb 341 satır). Doğrulama: `uv run ruff check` ve `uv run python -m py_compile` exit 0.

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
- Graphify güncellendi: `graphify update .` ve `graphify export obsidian` 2026-05-23 tarihinde başarıyla çalıştı; 6034 Obsidian note ve `graph.canvas` üretildi. Skill sürüm uyarısı ve HTML viz node-limit uyarısı non-blocking.
