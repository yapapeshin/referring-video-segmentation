# Referring Video Object Segmentation (RVOS)

Курсовой проект: **пространственно-временная локализация и трекинг объектов по текстовым ориентирам**.
Вход — последовательность кадров + текстовое описание объекта. Выход — бинарная маска этого объекта для каждого кадра.

Сравниваются два решения:
- **Классическое решение:** цветовой HSV-порог по словам фразы / GrabCut + перенос масок оптическим потоком **Лукаса–Канаде**.
- **Основная модель:** **OWLv2** (open-vocabulary детектор: текст → bbox на одном из первых кадров) + **SAM 2.1 hiera-small** (видеопредиктор: bbox → маски на всех кадрах, вперёд и назад).

Датасет — **DAVIS 2017 (480p)**, официальный val-сплит. Текстовые маркеры составлены вручную (`src/expressions.json`).

---

## Структура проекта

```
.
├── out/                  
│                   
├── src/
│   ├── utils.py          # пути, set_seed(42), загрузка кадров и GT-масок
│   ├── metrics.py        # метрики
│   ├── baseline.py       # классическое решение
│   ├── model.py          # OWLv2 + SAM 2 (ReferringVOS)
│   ├── run.py            # прогон обоих решений, results.csv, визуализации
│   └── expressions.json  # текстовые маркеры
├── results.csv           # метрики по каждому
├── run_rvos.ipynb        # полный пайплайн
└── README.md
```

Данные (`data/DAVIS/`) в репозиторий не входят — скачиваются отдельно, см. ниже.

---

## Инструменты

| Инструмент | Назначение |
|---|---|
| Python 3.13, Google Colab (GPU Tesla T4) | среда выполнения |
| PyTorch 2.x (CUDA) | инференс моделей |
| Hugging Face `transformers` | OWLv2 (`google/owlv2-base-patch16-ensemble`) |
| `sam2` (facebookresearch/sam2) | SAM 2.1 hiera-small, видеопредиктор |
| `huggingface_hub` | загрузка чекпойнта `sam2.1_hiera_small.pt` |
| OpenCV | HSV-порог, GrabCut, Лукас–Канаде, морфология, визуализации |
| SciPy / NumPy | метрики (distance transform, эрозия) |
| pandas | таблица результатов |

---

## Как запустить

### Вариант 1 — Google Colab

1. Открыть `run_rvos.ipynb` в Colab.
2. *Runtime → Change runtime type → **T4 GPU***.
3. **Runtime → Run all**

### Вариант 2 — локально / CLI

```bash
# 1. зависимости
pip install transformers huggingface_hub opencv-python-headless scipy pandas imageio
pip install git+https://github.com/facebookresearch/sam2.git

# 2. данные 
wget https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip
unzip -q DAVIS-2017-trainval-480p.zip -d data

# 3. запуск
python src/run.py blackswan   # тест на одном видео
python src/run.py             # полный запуск пайплайна
```

---

