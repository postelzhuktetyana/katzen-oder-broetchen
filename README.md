# Katzen oder Brötchen (Кіт чи булочка?)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/postelzhuktetyana/katzen-oder-broetchen/blob/main/cat_or_bun_classifier.ipynb)

1. **Курсова робота**: Класифікатор зображень "Кіт чи булочка?".
2. **Методологія**: Побудовано на базі навчального курсу [Fast.AI](https://course.fast.ai/) (синтез уроку Jeremy Howard *"Is it a bird? Creating a model from your own data"* та розділів *Fastbook Ch. 1 & 2*).
3. **Особливості**:
   - **Google Colab GPU**: Навчання налаштовано безпосередньо для **Google Colab (NVIDIA T4 GPU)** з архітектурою **ResNet-34**, `Resize(460)` та розміром батчу `bs=32`.
   - **Підготовлений датасет із Google Drive**: Попередньо зібраний та очищений датасет завантажується напряму з Google Drive (`MyDrive/katzen-oder-broetchen/data/cats_and_buns.zip` або `cats_and_buns/`), без веб-скрейпінгу чи додаткового видалення файлів під час навчання.
   - **Незалежна багатоміткова класифікація (Multi-Label Sigmoid)**: Замість бінарного прапорця або зв'язаного Softmax (`Cat + Bun = 100%`), модель використовує `MultiCategoryBlock` (`BCEWithLogitsLossFlat` + **Sigmoid**) з негативним класом `other` (`[]`). Ймовірність кожної категорії оцінюється незалежно (поріг `50%`), що дозволяє отримувати 4 стани: `CAT`, `BUN`, `BOTH` (неоднозначний "кіт-булочка") або `NEITHER` (інший об'єкт).
   - **Перевірка навчання (Confusion Matrices)**: Оцінка якості навчання виконується через покласові матриці помилок (`2×2` Confusion Matrices із Precision та Recall для `bun` і `cat`).

---

## 📁 Структура проєкту (Project Structure)

- 📓 [`cat_or_bun_classifier.ipynb`](cat_or_bun_classifier.ipynb): Основний навчальний Jupyter Notebook для **Google Colab**: завантаження підготовленого датасету з Google Drive, Presizing-аугментація, тонке налаштування `ResNet-34`, перевірка навчання через матриці помилок (`Confusion Matrices`), порівняльний експеримент із власною згортковою мережею з нуля (`Custom Scratch CNN`) та експорт обох моделей.
- 📥 [`cat_or_bun_downloader.ipynb`](cat_or_bun_downloader.ipynb): Окремий локальний ноутбук для збору датасету (Bing, DuckDuckGo, `bing-image-downloader`, Wikimedia Commons), фільтрації пошкоджених/дубльованих фото та пакування `data/cats_and_buns.zip` для Google Drive / Colab.
- 🧪 [`cat_or_bun_tester.ipynb`](cat_or_bun_tester.ipynb): Інтерактивний ноутбук для порівняльного тестування двох моделей (`models/cat_or_bun_multilabel_model.pkl` — переднавчений `ResNet-34` та `models/cat_or_bun_scratch_model.pkl` — власна `Custom Scratch CNN` без переднавчання): вибір зображень через інтерактивний файловий браузер, drag-and-drop віджет завантаження з комп'ютера та пліч-о-пліч візуалізація незалежних Sigmoid-ймовірностей з порогом `50%`.
- 🌐 [`app.py`](app.py): Локальний веб-застосунок на Gradio з німецькомовним інтерфейсом для швидкого порівняння обох моделей (`Pretrained ResNet-34` та `Custom Scratch CNN`) на одному зображенні (підготовлений для подальшого деплою на Hugging Face Spaces).
- 📋 [`DESIGN.md`](DESIGN.md): Повний оновлений технічний дизайн-документ проекту.
- 📦 [`requirements.txt`](requirements.txt): Залежності для локального віртуального середовища (із сумісністю `ipywidgets` та `bing-image-downloader`).
- 📂 `data/cats_and_buns/`: Каталог із завантаженими зображеннями (`cat/`, `bun/` та негативні приклади `other/`), створюється автоматично.
- 📂 `testing_images/`: Каталог із зовнішніми тестовими зображеннями для перевірки узагальнення моделі (`katzebroetchen.jpg`).
- 📂 `models/`: Каталог для збереження експортованих моделей: `cat_or_bun_model.pkl` (базова Softmax-модель), `cat_or_bun_multilabel_model.pkl` (незалежна Sigmoid-модель на базі ResNet) та `cat_or_bun_scratch_model.pkl` (власна CNN-модель з нуля без переднавчання).

---

## 🚀 Запуск проєкту (Getting Started)

### Варіант 1: Локальне середовище (Local Virtualenv)

1. Створіть та активуйте віртуальне середовище (рекомендовано Python 3.10 - 3.12):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Встановіть оновлені залежності:
   ```bash
   pip install -r requirements.txt
   ```
3. Запустіть Jupyter Lab або Notebook:
   ```bash
   jupyter lab
   ```
4. Відкрийте та виконайте `cat_or_bun_classifier.ipynb`.

### Варіант 2: Google Colab (основне середовище навчання)

1. Завантажте підготовлений `data/cats_and_buns.zip` у Google Drive за шляхом `MyDrive/katzen-oder-broetchen/data/cats_and_buns.zip`.
2. Відкрийте `cat_or_bun_classifier.ipynb` у Google Colab та увімкніть GPU (`Runtime -> Change runtime type -> T4 GPU`).
3. Виконайте всі клітинки по порядку (`Runtime -> Run all`) і підтвердьте доступ до Google Drive.

### Варіант 3: Локальний веб-інтерфейс Gradio (`app.py`)

1. Переконайтеся, що обидві навчені моделі знаходяться у `models/` (`cat_or_bun_multilabel_model.pkl` та `cat_or_bun_scratch_model.pkl`).
2. Запустіть веб-застосунок у середовищі з встановленими залежностями з `requirements.txt`:
   ```bash
   python app.py
   ```
3. Відкрийте локальну адресу (зазвичай `http://127.0.0.1:7860`) у браузері для тестування зображень та прикладів із `testing_images/`.
