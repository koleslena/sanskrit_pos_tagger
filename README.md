
# 🕉️ Sanskrit Tagger

Вспомогательная библиотека для сегментации и морфологического теггинга предложений на санскрите с использованием предобученных моделей.

Работает на основе моделей из проекта [sanskrit_nlp_models](https://github.com/koleslena/sanskrit_nlp_models)

## Основные возможности:

- **Сегментация текста:** Снятие сандхи, разделение текста на слова и основы в сложных словах.

- **Морфологический анализ:** Определение части речи (POS), падежа, рода, числа и глагольных форм.

- **Factory-интерфейс:** Удобное создание моделей одной функцией.

- **Поддержка IAST, HK, Devanagari:**  Работает с латинской транслитерацией санскрита.

- **Дополнительно:** Поддержка Beam Search для генерации нескольких альтернативных вариантов сегментации.

## 📊 Препроцессинг

Пайплайн предобработки включает:
* Фильтрацию непечатных Unicode-символов (ZWNJ `\u200c`, ZWJ `\u200d`, невидимые пробелы) без повреждения структуры строк для корректного разбиения.
* Нормализацию знаков препинания (замена ведийских данд `।`, `॥` и западной пунктуации на пробелы).
* Перевод в систему SLP1, так как модели обучены на данный в SLP1. Ответ выводится в системе IAST.

## 🚀 Быстрый старт (Quick Start)

```bash
pip install sanskrit_tagger
```

### 📥 Загрузка моделей

Модели обучались на корпусе санскритских текстов и доступны напрямую через `torch.hub`. Вы можете выбрать одну из архитектур:

```python
import torch

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# загрузка модели классификации
model = torch.hub.load('koleslena/sanskrit_nlp_models', 'pos_tagger_model', device=device, force_reload=True)

# загрузка модели сегментации
model_segmenter = torch.hub.load('koleslena/sanskrit_nlp_models', 'segmenter_model', device=device, force_reload=True)
```

```python
from sanskrit_tagger.tagger_factory import get_pos_tagger, get_segmenter

# Создание сегментатора
segmenter = get_segmenter(model_segmenter, device=device)

test_splitter_sentences = ["agnihotrātsamutthāya harṣeṇa mahatānvitā",
                            "uvāca cainaṁ varadā vacanaṁ pārthivaṁ tadā"]

# Получение разделения
segmented = segmenter(test_splitter_sentences)

for sent, predicted in zip(test_splitter_sentences, segmented):
    print(f"Input:  {sent}")
    print(f"Output: {predicted}")

# Создание теггера 
pos_tagger = get_pos_tagger(model, device=device)

# Текст должен быть разбит на слова
sentence = " ".join(segmented)

# Получение результата
for sent_tokens, sent_tags in zip(sentence.split(), pos_tagger(sentence)):
    print(' '.join('{}-{}'.format(tok, tag) for tok, tag in zip(sent_tokens, sent_tags)))

```

## ✏️ Корректор текста после OCR

Исправляет ошибки распознавания в санскритском тексте в деванагари:
перепутанные буквы, потерянные и лишние пробелы, цифру `५` на месте
авагрихи, вирамы и анусвары. Модель не переписывает текст заново, а
помечает отдельные символы, поэтому вместе с исправленной строкой
возвращается список правок с местом и уверенностью.

```python
from sanskrit_tagger.tagger_factory import load_corrector

corrector = load_corrector()          # веса скачиваются с Hugging Face Hub
result = corrector("कल्पे५पि कल्प्या अनुपाततो५त इति सुगमम् ।")

print(result.text)
for edit in result.edits:
    print(edit.start, edit.end, repr(edit.was), "->", repr(edit.now),
          round(edit.confidence, 2))
```

- `corrector(text, threshold=0.6)` — оставить только правки с уверенностью
  не ниже порога. По умолчанию у денойзера 0.5, у модели правок 0.3 (всё,
  что она предлагает). Денойзер на 0.6 правит меньше, зато вдвое реже
  портит верные слова.
- `corrector([text1, text2])` — список текстов, в ответ список результатов.
- `load_corrector(model="tagger")` — взять модель правок из версии 0.4.0
  даже тогда, когда в репозитории весов есть денойзер. По умолчанию
  (`model="auto"`) берётся денойзер, если он выложен: он в каждой позиции
  называет знак, который там должен стоять, и правит точнее. Какая модель
  загружена, видно по `corrector.kind` (`"denoiser"` или `"tagger"`).
- `load_corrector(hybrid=False)` — для модели правок: одни головки, быстрее
  и один файл весов, но лишних правок больше. Денойзеру гибрид не нужен.

Версии 0.4.0 и 0.4.1 денойзер не понимают и продолжают загружать модель
правок: денойзер лежит в репозитории весов в отдельном файле.

Текст корректора не проходит через препроцессинг теггера: дефисы, цифры и
данды сохраняются. Вход — деванагари.

Отдельно можно пометить слова, которых нет в лексиконе словоформ. Это не
исправление, а подсказка, куда смотреть: в распознанном тексте такое слово
ошибочно чаще, чем в половине случаев.

С 0.4.3 слово признаётся и тогда, когда части составного слова слились по
сандхи гласных (महा + ईश्वर -> महेश्वर, प्रति + उपकार -> प्रत्युपकार), а конец
слова изменён внешним сандхи (रामो, पुनर्, तद्). Вместе с расширенным
лексиконом на валидации бенчмарка зря помечается 9.9% верных слов вместо
14.8%, а среди помеченных ошибок 59% вместо 53%; находится половина слов с
ошибкой вместо 58%. Прежний разбор — `Lexicon(forms, sandhi=False)`.
Части короче четырёх букв в разбор не берутся (иначе признаётся любая
бессмыслица), поэтому सार्धैकरूप्यकं с एक посередине по-прежнему помечается.

```python
from sanskrit_tagger.tagger_factory import load_lexicon
from sanskrit_tagger.corrector.lexicon import suspicious

lexicon = load_lexicon()
for start, end, word in suspicious(result.text, lexicon):
    print(start, end, word)
```

## 📊 Пример вывода (Output Example)

Библиотека возвращает детальные теги для каждого токена:
```
atha-ADV kanyā-NOUN Gen Fem Sing pradāne-NOUN Loc Neut Sing...
```

## 🛠 Технические подробности

Библиотека инкапсулирует логику предобработки и пост-обработки векторов предсказаний моделей, позволяя сосредоточиться на лингвистическом анализе, а не на тензорах.


