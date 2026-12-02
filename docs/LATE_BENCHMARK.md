# Бенчмарк дней 88–90

Протокол: [pipeline/late_config.json](../pipeline/late_config.json). Обучение — день 02, 11:00–12:00; validation — день 02, 12:00–12:30; test — дни 88, 89 и 90, 12:30–13:30. Когорта определяется только по train. Для каждого test-окна учитывается покрытие исходной когорты.

Подготовку и оценку выполняют существующие `pipeline.prepare`, `pipeline.reference` и `evaluation.submit`. Отдельных загрузчика, обучения, восстановления моделей и публикации таблицы нет.

```bash
python -m pipeline.prepare run --netflow data/raw/netflow_day-02.bz2 data/raw/netflow_day-88.bz2 data/raw/netflow_day-89.bz2 data/raw/netflow_day-90.bz2 --config pipeline/late_config.json --output-dir runs/late_benchmark/data/processed --data-kind lanl --source-note "LANL Unified Host and Network Dataset 2017, NetFlow"
python -m pipeline.reference --processed-dir runs/late_benchmark/data/processed --output-dir runs/late_benchmark/data/reference
python -m evaluation.submit --board runs/late_benchmark --all --force
```

Перед последней командой в `runs/late_benchmark/submissions/<метод>/` нужны карточка, исходные векторы `embeddings.csv` и векторы каждого test-окна: `test.csv`, `test_day89.csv`, `test_day90.csv`. Их получают исходной моделью с зафиксированными весами и предобработкой. Для моделей с общей системой координат также нужен `SHARED_COORDINATES`. Отсутствующий checkpoint нельзя заменять переобученной похожей архитектурой или историческим score.

Результаты, эталоны и новая таблица остаются в игнорируемой `runs/late_benchmark/`. Основной scoreboard дней 14–16 не изменяется. Отсутствие хотя бы одного объявленного эталона, включая день 90, останавливает запуск. Метрики и формула score используются без изменений, включая метрики Тихона.

Это подготовленный протокол и отдельный запуск, а не утверждение о завершённой переоценке всех моделей. Новые числа публикуются после проверки исходных моделей и полного прогона; результаты закрытого PR #186 в основной scoreboard не переносятся.
