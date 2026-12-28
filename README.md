# Обнаружение зон затопления по спутниковым снимкам

Сравнение свёрточной сети **U-Net** и **Vision Transformer (ViT-B/16)** в задаче сегментации воды на снимках Sentinel-1 и Sentinel-2. Данные: [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11).

Проект выполняется в рамках выпускной квалификационной работы, Московский авиационный институт (МАИ).

- Автор: Зауди Яссин, группа М8О-101СВ-26
- Научный руководитель: Стрижак Сергей Владимирович

## Состояние работы

- [x] Изучение литературы
- [x] Анализ набора данных, нормализация, формирование выборок
- [x] Код моделей, обучения и оценки
- [ ] Обучение U-Net
- [ ] Обучение Vision Transformer
- [ ] Сравнение моделей и анализ ошибок

Результаты появятся здесь после обучения.

## Структура

```
configs/        параметры экспериментов: unet.yaml, vit.yaml
floodseg/       data.py     чтение, нормализация, аугментация
                models.py   U-Net и ViT
                losses.py   перекрёстная энтропия + Dice
                metrics.py  IoU, F1, Precision, Recall
                engine.py   оценка, загрузка весов
scripts/        скачивание, анализ, обучение, оценка, рисунки
tests/          тесты на синтетических данных
results/        метрики и рисунки
```

## Установка

Нужен Python 3.10 или новее. Для обучения рекомендуется GPU.

```bash
git clone <адрес репозитория>
cd flood-segmentation
pip install -r requirements.txt
python -m pytest -q
```

В Google Colab включите GPU и ставьте `!` перед командами, а вместо `cd` используйте `%cd`.

## Данные

Для скачивания нужен [gsutil](https://cloud.google.com/storage/docs/gsutil_install).

```bash
bash scripts/download_data.sh
```

Скрипт загружает только вручную размеченную часть набора (446 фрагментов 512×512) и файлы разделения:

```
data/sen1floods11/
├── S1Hand/      Sentinel-1: VV, VH
├── S2Hand/      Sentinel-2: 13 каналов
├── LabelHand/   маски: 1 вода, 0 не вода, -1 нет данных
└── splits/      flood_{train,valid,test,bolivia}_data.csv
```

| Выборка | Фрагментов | Назначение |
|---|---|---|
| train | 252 | обучение |
| valid | 89 | выбор лучшей эпохи |
| test | 90 | итоговая оценка |
| bolivia | 15 | проверка на событии, не вошедшем в обучение |

## Запуск

```bash
# 1. Анализ набора и статистики каналов
python scripts/analyze_dataset.py
python scripts/compute_stats.py --sensor s1

# 2. Обучение
python scripts/train.py --config configs/unet.yaml --seed 0
python scripts/train.py --config configs/vit.yaml --seed 0

# 3. Оценка на test и bolivia
python scripts/evaluate.py --checkpoint runs/unet_s1_seed0/best.pt
python scripts/evaluate.py --checkpoint runs/vit_s1_seed0/best.pt

# 4. Сводная таблица и рисунки
python scripts/compare.py
python scripts/visualize.py --checkpoint runs/unet_s1_seed0/best.pt --count 8
```

Для надёжного сравнения повторите обучение с `--seed 1` и `--seed 2`: `compare.py` посчитает среднее и отклонение.

## Настройки

| Параметр | Значения |
|---|---|
| `data.sensor` | `s1` (2 канала), `s2` (13), `s1s2` (15) |
| `data.norm` | `global`: статистики обучающей выборки; `per_chip`: статистики самого снимка |
| `model.pretrained` | только для ViT: веса ImageNet |
| `train.batch_size` | уменьшите, если не хватает памяти GPU |

После замены данных в `train` удалите `data/sen1floods11/stats_*.json`, чтобы статистики пересчитались.

## Методика

- Пиксели без разметки исключены из функции потерь и метрик.
- Средние и отклонения для `global` считаются только по обучающей выборке.
- TP, FP и FN суммируются по всем пикселям выборки, метрики относятся к классу воды.
- Условия обучения одинаковы: AdamW, косинусное расписание, отражения и повороты на 90°, выбор эпохи по IoU на `valid`.
- Метрики выводятся и отдельно по странам.

## Ограничения

- По умолчанию ViT использует веса ImageNet, а U-Net обучается с нуля. Чтобы отделить влияние архитектуры от предобучения, обучите ViT ещё раз с `pretrained: false`.
- Выборки train, valid и test содержат фрагменты одних и тех же событий, поэтому оценка на `test` может быть завышена. Обобщение показывает `bolivia`, но это всего 15 фрагментов.
- Маска включает и постоянные водоёмы, а не только затопление.

## Источники

1. Bonafilia D. et al. Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1. CVPR Workshops, 2020.
2. Ronneberger O., Fischer P., Brox T. U-Net: convolutional networks for biomedical image segmentation. MICCAI, 2015.
3. Dosovitskiy A. et al. An image is worth 16x16 words: transformers for image recognition at scale. ICLR, 2021.
