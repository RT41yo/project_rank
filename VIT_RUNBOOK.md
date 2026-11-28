# ViT: текущий рабочий контур

Полный научный план: [VIT_EXPERIMENT_PLAN.md](VIT_EXPERIMENT_PLAN.md).
Команды из корня проекта. Результаты ViT изолированы в `results/vit/`.

## Окружение

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m project_rank.check_environment
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m pytest -q
```

Не копировать версии PyTorch из README коллеги без проверки CUDA.
CPU-тесты не подтверждают GPU-совместимость — нужен настоящий backward.

## Synthetic smoke (не научный результат)

```bash
.venv/bin/python -m project_rank.train --config configs/vit/smoke.json
.venv/bin/python -m project_rank.evaluate \
  --config configs/vit/smoke.json \
  --checkpoint results/vit/smoke/best.pt \
  --split validation --output results/vit/smoke/validation.json
.venv/bin/python -m project_rank.analyze \
  --config configs/vit/smoke.json \
  --checkpoint results/vit/smoke/best.pt \
  --output-dir results/vit/smoke/rank_analysis --max-samples 8 --ranks-only
.venv/bin/python -m project_rank.benchmark \
  --checkpoint results/vit/smoke/best.pt --device cpu \
  --batch-size 4 --warmup 2 --iterations 5 \
  --output results/vit/smoke/benchmark.json
```

Synthetic E2E-тест проверяет также физический перенос в меньший MLP,
fine-tune и загрузку checkpoint. Старые checkpoint без `model_spec`
интерпретируются как ResNet, а не угадываются по числу ширин.

## Baseline — следующий длительный этап

Только после GPU/overfit-проверок из плана; не запускать сетку сразу:

```bash
.venv/bin/python -m project_rank.train --config configs/vit/baseline.json
```

`device=cuda` задан явно, чтобы не начать случайно 160 эпох на CPU.
Baseline-конфиг сохраняет SGD-рецепт коллеги. Test не используется для
решения о смене рецепта. Перед повторным запуском проверить, что каталог
результатов не содержит нужного незавершённого/завершённого обучения:
нынешний train не является полноценным restart. Для ViT перезапись
best/last/history запрещена без явного `overwrite=true`. Только synthetic
smoke разрешает перезапись. Baseline сохраняет также промежуточные веса
epoch_000/001/010/040/080/120/160.pt для offline ERank.

После завершения можно собрать ранги:

```bash
.venv/bin/python -m project_rank.analyze \
  --config configs/vit/baseline.json \
  --checkpoint results/vit/baseline_seed1/best.pt \
  --output-dir results/vit/rank_analysis_seed1 --max-samples 5000 --ranks-only
.venv/bin/python -m project_rank.pruning_criteria \
  --config configs/vit/baseline.json \
  --checkpoint results/vit/baseline_seed1/best.pt \
  --output results/vit/rank_analysis_seed1/pruning_scores.json --max-samples 5000
```

## Отдельный AdamW pilot после SGD baseline

SGD baseline завершена: 160 эпох, best validation accuracy 76.10% на эпохе
158; gate 80% не пройден. Результат сохранён и не перезаписывается.
Test не оценивался. Сводка: `reports/data/vit/baseline_sgd_v1.json`.

Согласованный отдельный pilot: `configs/vit/baseline_adamw_pilot.json`.
Данные, seed=1, архитектура, аугментации, batch128 и 160 эпох неизменны.
Модель обучается с нуля, не получает веса SGD-модели.

| Настройка | Значение |
|---|---:|
| Оптимизатор | AdamW |
| Peak LR | 0.0003 |
| Betas / eps | (0.9, 0.999) / 1e-8 |
| Weight decay | 0.05 |
| Исключения decay | bias, LayerNorm affine, CLS/position embeddings |
| Warmup | 5 эпох, start factor 0.01 |
| Затем | Cosine до нуля |

LR используется с 3e-6 на эпохе 1 до 3e-4 на эпохе 6, затем снижается.
`learning_rate_used` в history — LR выполненной эпохи; прежнее поле
`learning_rate` оставлено совместимым и содержит LR ПОСЛЕ scheduler.step.

```bash
.venv/bin/python -m project_rank.train --config configs/vit/baseline_adamw_pilot.json
```

Лог фонового запуска: `results/vit/baseline_adamw_pilot_seed1/train.log`.
Новый каталог и protocol_id отделяют pilot от SGD. После 160 эпох проверить
качество на validation, finite loss, полноту истории и checkpoint.
До фиксации ViT-рецепта не запускать сетку и не оценивать test.
При принятии нового рецепта применить его ко ВСЕМ ViT-методам; прежние
SGD-результаты не смешивать с основной AdamW-кривой. Технический gate
не является доказательством превосходства оптимизатора по одному seed.

### Полученный результат pilot

160 эпох завершены. Best validation accuracy **82.76%** (эпоха 152),
на 6.66 п.п. выше SGD. Технический gate 80% пройден; test не оценивался.
При этом train accuracy ≈99.99%, validation loss=1.1878 — выше, чем у SGD.
Это ограничение/признак переобучения, а не повод автоматически подбирать
рецепт по тому же validation бесконечно. Сводка:
`reports/data/vit/baseline_adamw_pilot_v1.json`.

Критерии собираются отдельно от SGD:

```bash
.venv/bin/python -m project_rank.analyze \
  --config configs/vit/baseline_adamw_pilot.json \
  --checkpoint results/vit/baseline_adamw_pilot_seed1/best.pt \
  --output-dir results/vit/rank_analysis_adamw_pilot_seed1 \
  --max-samples 5000 --ranks-only
.venv/bin/python -m project_rank.pruning_criteria \
  --config configs/vit/baseline_adamw_pilot.json \
  --checkpoint results/vit/baseline_adamw_pilot_seed1/best.pt \
  --output results/vit/rank_analysis_adamw_pilot_seed1/pruning_scores.json \
  --max-samples 5000
```

## Первый p060-опыт (stage D)

После успешного pilot фиксируем `vit_cifar10_adamw_v1`: тот же AdamW-рецепт
для всех scratch-методов. Pilot checkpoint служит baseline; его старое имя
и protocol_id сохраняются как provenance, повторно baseline не обучается.
SGD остаётся отдельным предварительным опытом.

| Запуск | Архитектура | Инициализация | Эпохи | Peak LR |
|---|---|---|---:|---:|
| erank_per_image scratch | ERank-профиль | Случайная | 160 | 3e-4 |
| random_arch1001 scratch | Random-профиль | Случайная | 160 | 3e-4 |
| l1 fine-tune | Тот же ERank-профиль | L1 из baseline | 30 | 3e-5 |
| random fine-tune | Тот же ERank-профиль | Mask seed2001 из baseline | 30 | 3e-5 |
| erank_subspace fine-tune | Тот же ERank-профиль | Subspace из baseline | 30 | 3e-5 |

У ВСЕХ пяти моделей 3 217 542 параметра и 226 030 464 MACs/image.
В трёх fine-tune совпадают ширины каждого блока. Train/data seed=1.
Во всех ветках AdamW WD=0.05 с теми же исключениями, warmup5 от factor0.01,
затем cosine. Fine-tune получает LR в 10 раз меньше, не SGD LR=0.01.
Короткие fine-tune не сохраняют дополнительные rank-checkpoints, scratch
сохраняет 0/1/10/40/80/120/160. Веса и optimizer scratch НЕ наследуются.

Подготовка (один раз; существующие каталоги НЕ перезаписываются):

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -m project_rank.prepare_vit_p060
```

Команда собирает covariance по 5 000 validation (без CLS), создаёт 3 init.pt,
пять JSON-конфигураций и `configs/vit/p060_stage_d_seed1/manifest.json`.
В manifest фиксируются SHA256 baseline, init и конфигураций, параметры/MACs,
seeds и происхождение. Индексы нейронов:
`results/vit/p060_stage_d_seed1/selected_neurons.json`.

Запуск или проверка/пропуск полностью завершённых запусков:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -u -m project_rank.run_vit_study
```

Порядок: initial validation трёх init, scratch ERank, scratch random, затем
fine-tune L1/random/subspace. Обучения последовательны, test НЕ загружается.
Каждый run имеет свой `train.log` в `results/vit/p060_stage_d_seed1/<run>/`.
Общий лог фонового runner: `/tmp/opencode/vit_p060_stage_d_seed1.log`.
Состояния: `results/vit/p060_stage_d_seed1/run_status.json`.
После завершения: `results/vit/p060_stage_d_seed1/validation_summary.json`.

Первый stage D завершён (160/160/30/30/30 эпох). Validation accuracy:
ERank scratch 82.66%, random architecture 82.64%, L1 FT 81.38%,
random-mask FT 81.32%, subspace FT 82.44%. Test не оценивался.
Разница scratch всего 0.02 п.п.; не объявлять её доказанным преимуществом.
Публичная JSON/CSV-сводка — `reports/data/vit/p060_stage_d_validation.*`,
интерпретация и таблица initial/final — `reports/VIT_REPORT.md`.

Пропуск обучения разрешается только после сверки всей истории 1…N,
config, best/last checkpoint и числа изображений. Неполный запуск вызывает
ошибку, а не считается завершённым; автоматического restart ещё нет.
Не удалять и не перезаписывать частичный результат без отдельного решения.
Повторная подготовка поверх существующих init запрещена. Повторный runner
защищён файловой блокировкой от двух одновременных запусков одной серии.

## Контрольная точка P2: полная scratch-сетка p060

Фиксируем шесть критериев (три ERank, L1, Taylor, uniform) и 10 random-профилей
`1001…1010`. Scratch 160 эпох, AdamW, `train_seed=1`. Два готовых scratch-запуска
из stage D сверяются с конфигурацией baseline и не переобучаются. Fine-tune
не включается в эту сетку. Test не загружается.

L1 и Taylor используют тот же алгоритм, что ResNet: L2-нормировка внутри
блока, удаление групп по два с минимальной важностью на сэкономленный
параметр. Заменяется только счётчик параметров. На p060 все профили, кроме
uniform, содержат 3 217 542 параметра; uniform больше на 0.048%.
Совпадения ширин записываются как aliases; в фактическом p060 их нет.

Подготовка из существующих рангов и локальных L1/Taylor-оценок:

```bash
.venv/bin/python -m project_rank.build_vit_architectures \
  --config configs/vit/baseline_adamw_pilot.json \
  --ranks reports/data/vit/rank_analysis_adamw_pilot_seed1/ranks.csv \
  --scores results/vit/rank_analysis_adamw_pilot_seed1/pruning_scores.json \
  --output reports/data/vit/architectures_p060_grid.json \
  --target-param-ratios 0.60
.venv/bin/python -m project_rank.prepare_vit_grid
```

Если локальный файл L1/Taylor отсутствует, сначала восстановить его командой
`pruning_criteria` для AdamW baseline выше. Подготовку выполнять один раз,
не перезаписывая файлы зафиксированной сетки.

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -u -m project_rank.run_vit_study \
  --manifest configs/vit/p060_grid_seed1/manifest.json \
  --publish-dir reports/data/vit
```

Логи/статус: `results/vit/p060_grid_seed1/grid.log`, `run_status.json` и
индивидуальные `train.log`. Когда все 16 точек проверены, runner сохраняет
`reports/data/vit/p060_grid_validation.json` и `.csv`: оценки по каждому
профилю, среднее и выборочное стандартное отклонение по 10 random-профилям.
Частичное обучение не считается завершённым и не перезаписывается.
На этой контрольной точке не запускаются другие бюджеты или train seeds.

## Контрольная точка: повторы p060 с train seed 2 и 3

Восемь фиксированных профилей: полная baseline, per-image/pooled/weight
ERank, L1, Taylor, uniform и случайный профиль `random_arch1001`.
Он выбран заранее, а не по максимуму точности из десяти случайных профилей.
Восемь результатов seed 1 переиспользуются, ещё 16 моделей обучаются с нуля
по 160 эпох. AdamW-рецепт не меняется, ранги и ширины не пересчитываются.

```bash
.venv/bin/python -m project_rank.prepare_vit_repeats
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -u -m project_rank.run_vit_study \
  --manifest configs/vit/p060_repeats/manifest.json \
  --publish-dir reports/data/vit
```

Подготовка требует завершённых результатов seed 1 и выполняется один раз.
Лог фонового запуска: `results/vit/p060_repeats/repeats.log`; статус и
индивидуальные логи находятся там же. После проверки всех запусков появятся
`reports/data/vit/p060_repeats_validation.json` и `.csv`: по каждому
профилю результаты seed 1/2/3, среднее, выборочное стандартное отклонение
и средние попарные разницы относительно baseline и `random_arch1001`.

Как в протоколе коллеги, seed меняет и разбиение CIFAR-10 на train/validation.
Внутри seed все методы используют одно разбиение. Профили построены один
раз по seed 1; повторы не проверяют стабильность самого выбора архитектуры
и не являются независимой test-оценкой. Не смешивать разброс этих запусков
с разбросом десяти random-профилей при seed 1. Test и остальные бюджеты
на этой контрольной точке не запускаются.

## Контрольная точка: scratch-сетки p050 и p040

Те же ранги и оценки L1/Taylor, AdamW-рецепт и `train_seed=1`, что в p060.
На каждом бюджете шесть методов и 10 random-профилей (`1001…1010`),
обучение с нуля по 160 эпох. Совпадений нет: 32 новых запуска.

```bash
.venv/bin/python -m project_rank.build_vit_architectures \
  --config configs/vit/baseline_adamw_pilot.json \
  --ranks reports/data/vit/rank_analysis_adamw_pilot_seed1/ranks.csv \
  --scores results/vit/rank_analysis_adamw_pilot_seed1/pruning_scores.json \
  --output reports/data/vit/architectures_p050_p040_grid.json \
  --target-param-ratios 0.50 0.40
.venv/bin/python -m project_rank.prepare_vit_grid --budget p050 \
  --architectures reports/data/vit/architectures_p050_p040_grid.json
.venv/bin/python -m project_rank.prepare_vit_grid --budget p040 \
  --architectures reports/data/vit/architectures_p050_p040_grid.json
```

Подготовка выполняется один раз. Не перезаписывать замороженные входы:
обучение использует их SHA256. Для новой попытки запуска очереди нужен
свежий `--artifact-dir`; завершённые эксперименты runner переиспользует,
а при наличии частичного обучения останавливается, не перезаписывая его.

```bash
systemd-run --user --wait --pipe --unit=vit-p050-p040-guarded \
  --working-directory="$PWD" --setenv=OMP_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=4 \
  --property=MemoryAccounting=yes --property=MemoryHigh=5G --property=MemoryMax=8G \
  --property=MemorySwapMax=0 --property=OOMPolicy=kill \
  "$PWD/.venv/bin/python" -u -m project_rank.run_vit_guarded \
  --artifact-dir results/vit/p050_p040_queue \
  configs/vit/p050_grid_seed1/manifest.json configs/vit/p040_grid_seed1/manifest.json
```

Прогресс: `results/vit/p050_p040_queue/queue.log`, журнал памяти `memory.jsonl`.
Очередь требует не менее 10 ГиБ доступной ОЗУ перед каждым бюджетом и
останавливает обучение после двух последовательных замеров ниже 3 ГиБ.
Итоговые таблицы `reports/data/vit/p050_grid_validation.*` и
`p040_grid_validation.*` содержат разницы и с полной baseline, и со средним
random. Test, новые повторы seed и другие бюджеты в эту очередь не входят.

## Контрольная точка: завершение одношаговой сетки ViT

К готовым `p060`, `p050` и `p040` добавляются `p090`, `p080`, `p070` и `p035`.
На каждом бюджете три варианта ERank, L1, Taylor, uniform и десять random-профилей.
Все 64 новых модели обучаются с нуля по 160 эпох при `train_seed=1`.
Ранговые оценки, baseline и AdamW-рецепт не меняются. `p035` — отдельная
точка ViT, а не прямой эквивалент `p030` ResNet.

```bash
.venv/bin/python -m project_rank.build_vit_architectures \
  --config configs/vit/baseline_adamw_pilot.json \
  --ranks reports/data/vit/rank_analysis_adamw_pilot_seed1/ranks.csv \
  --scores results/vit/rank_analysis_adamw_pilot_seed1/pruning_scores.json \
  --output reports/data/vit/architectures_p090_p080_p070_p035_grid.json \
  --target-param-ratios 0.90 0.80 0.70 0.35
for budget in p090 p080 p070 p035; do
  .venv/bin/python -m project_rank.prepare_vit_grid --budget "$budget" \
    --architectures reports/data/vit/architectures_p090_p080_p070_p035_grid.json
done
```

Порядок запуска: `p090 → p080 → p070 → p035`. Параметры защиты те же, что
для `p050/p040`; используется отдельный каталог логов.

```bash
systemd-run --user --wait --pipe --unit=vit-full-grid-guarded \
  --working-directory="$PWD" --setenv=OMP_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=4 \
  --property=MemoryAccounting=yes --property=MemoryHigh=5G --property=MemoryMax=8G \
  --property=MemorySwapMax=0 --property=OOMPolicy=kill \
  "$PWD/.venv/bin/python" -u -m project_rank.run_vit_guarded \
  --artifact-dir results/vit/full_grid_queue \
  configs/vit/p090_grid_seed1/manifest.json configs/vit/p080_grid_seed1/manifest.json \
  configs/vit/p070_grid_seed1/manifest.json configs/vit/p035_grid_seed1/manifest.json
```

Прогресс: `results/vit/full_grid_queue/queue.log` и журналы отдельных запусков.
В фоновой команде после успеха очереди запускается построение кривых. Графики и
общую JSON/CSV-сводку можно перестроить без обучения, из семи JSON-сводок:

```bash
.venv/bin/python -m project_rank.plot_vit_grid
```

Результаты: `reports/data/vit/grid_curves_validation.*` и
`reports/figures/vit/quality_{parameters,macs}_validation.png`. Ось X использует
фактическое число параметров/MACs, полоса random — выборочное SD точности
десяти профилей на каждом бюджете, а не доверительный интервал. Не смешивать
одношаговую сетку seed 1 с повторами `p060` на других seed. Test и новые
повторные обучения в эту очередь не входят.

## Контрольная точка: целевые повторы p050

После полной одношаговой сетки проверяем, воспроизводится ли результат
`p050` при сужении ViT примерно вдвое. Это дополнение к повторам `p060`
по методологии коллеги, а не повтор всей сетки. Архитектуры ERank per-image,
uniform и `random_arch1001` взяты из фиксированного manifest `p050` seed 1.
Новых обучений шесть: три профиля × seed 2 и 3, по 160 эпох. Переиспользуются
три компактных запуска seed 1 и три полные ViT (seed 1/2/3). Их конфигурации,
полнота обучения и контрольные суммы проверяются до начала очереди.

Порог 0,5 п.п. — практический ориентир на validation, не критерий остановки
обучения и не статистическое доказательство эквивалентности. Сравнения
делаются внутри seed на одном разбиении данных; точность на test не измеряется.

```bash
.venv/bin/python -m project_rank.prepare_vit_repeats --budget p050
systemd-run --user --wait --pipe --unit=vit-p050-repeats-guarded \
  --working-directory="$PWD" --setenv=OMP_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=4 \
  --property=MemoryAccounting=yes --property=MemoryHigh=5G --property=MemoryMax=8G \
  --property=MemorySwapMax=0 --property=OOMPolicy=kill \
  "$PWD/.venv/bin/python" -u -m project_rank.run_vit_guarded \
  --artifact-dir results/vit/p050_repeats_queue configs/vit/p050_repeats/manifest.json
```

Лог: `results/vit/p050_repeats_queue/queue.log`. Итог:
`reports/data/vit/p050_repeats_validation.*`, с точностью и разницей к
полной модели по seed, средним, выборочным SD и отметкой о пороге.
Публикации `p060` не перезаписываются; fine-tune и test в очередь не входят.

## Контрольная точка: scratch против L1 fine-tune на p080/p060

Сравниваются четыре фиксированных профиля на каждом бюджете:
ERank per-image, ERank pooled, uniform и `random_arch1001`. В каждой паре
ширины всех MLP, train seed 1 и разбиение CIFAR-10 совпадают. Все восемь
scratch160 уже готовы. `p060` ERank per-image / L1 fine-tune30
переиспользуется из stage D; новых fine-tune семь.

Для всех используется L1-отбор строк `fc1` из одного `best.pt` полной ViT,
а не ERank-маска. Fine-tune: AdamW, пиковый LR `3e-5`, warmup 5 эпох,
cosine, тот же WD/AMP/batch. Ранги не пересчитываются. До обучения
снимается точность перенесённых весов на validation; test не загружается.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m project_rank.prepare_vit_finetunes
systemd-run --user --wait --pipe --unit=vit-scratch-vs-finetune-guarded \
  --working-directory="$PWD" --setenv=OMP_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=4 \
  --property=MemoryAccounting=yes --property=MemoryHigh=5G --property=MemoryMax=8G \
  --property=MemorySwapMax=0 --property=OOMPolicy=kill \
  "$PWD/.venv/bin/python" -u -m project_rank.run_vit_guarded \
  --artifact-dir results/vit/scratch_vs_finetune_queue \
  configs/vit/scratch_vs_finetune_seed1/manifest.json
```

Повторно не готовить непустой каталог: использовать готовый manifest.
Лог и замеры ОЗУ: `results/vit/scratch_vs_finetune_queue/`. Сводка из
восьми пар: `reports/data/vit/scratch_vs_finetune_validation.*`.
Время в сводке не включает обучение полной baseline, от которой зависит
ветка fine-tune. `p035` и остальные стадии в очередь не входят.

## Контрольная точка: перенос при фиксированных ширинах p035

Из готовой seed-1 сетки берётся один профиль `p035 erank_per_image`:
1 876 972 параметра, 139 119 744 MACs/image. L1, случайная маска
(`mask_seed=2001`) и `erank_subspace` оставляют одинаковое число нейронов
в каждом из 12 блоков. Источник — `best.pt` полной AdamW ViT. Для subspace
ковариация собирается на всём исходном validation-разбиении (5 000
изображений, без CLS), а ширины не пересчитываются. Для всех трёх масок
применяется тот же fine-tune30, что на `p060`. Scratch160 переиспользуется.

```bash
systemd-run --user --wait --pipe --unit=vit-p035-transfer-prepare \
  --working-directory="$PWD" --setenv=OMP_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=4 \
  --property=MemoryAccounting=yes --property=MemoryHigh=5G --property=MemoryMax=8G \
  --property=MemorySwapMax=0 --property=OOMPolicy=kill \
  "$PWD/.venv/bin/python" -u -m project_rank.prepare_vit_p035_transfer
systemd-run --user --wait --pipe --unit=vit-p035-transfer-guarded \
  --working-directory="$PWD" --setenv=OMP_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=4 \
  --property=MemoryAccounting=yes --property=MemoryHigh=5G --property=MemoryMax=8G \
  --property=MemorySwapMax=0 --property=OOMPolicy=kill \
  "$PWD/.venv/bin/python" -u -m project_rank.run_vit_guarded \
  --artifact-dir results/vit/p035_transfer_queue configs/vit/p035_transfer_seed1/manifest.json
```

Маски и инициализации: `results/vit/p035_transfer_seed1/`. В сводке
`reports/data/vit/p035_transfer_validation.*` отдельно указана точность сразу
после переноса и после обучения, с разницами к случайной маске, scratch и
полной ViT. Не перезаписывать готовые артефакты. Test и оценка чувствительности
блоков не входят в этот этап.

## Контрольная точка: чувствительность отдельных блоков

Одна оценка полной ViT плюс 24 варианта на validation seed 1.
Из `best.pt` полной AdamW ViT в каждом варианте переносятся веса по L1
в модель с одним MLP ширины 576 или 384 вместо 768. Другие блоки
сохраняются, обучения нет. Для Спирмена используются сохранённые
ранги и сырые L1/Taylor-оценки; два уровня сужения обрабатываются отдельно.

```bash
systemd-run --user --wait --pipe --unit=vit-layer-sensitivity \
  --working-directory="$PWD" --setenv=OMP_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=4 \
  --property=MemoryAccounting=yes --property=MemoryHigh=5G --property=MemoryMax=8G \
  --property=MemorySwapMax=0 --property=OOMPolicy=kill \
  "$PWD/.venv/bin/python" -u -m project_rank.vit_layer_sensitivity
```

Локальные таблицы: `results/vit/layer_sensitivity_seed1/`; опубликованные:
`reports/data/vit/layer_sensitivity_validation*`. График можно
воспроизвести из JSON без CIFAR-10 и весов:

```bash
.venv/bin/python -m project_rank.vit_layer_sensitivity \
  --plot-from reports/data/vit/layer_sensitivity_validation.json
```

## Контрольная точка: итеративный переход p080 → p060

Источник — `best.pt` одношаговой `p080 erank_per_image` scratch, seed 1.
ERank пересчитывается на исходных 5 000 validation-изображениях без CLS.
Новый профиль строится по ERank per-image с верхним пределом ширины
каждого MLP из `p080`. Цель — 60% параметров **полной** ViT.
Обе ветки используют этот профиль: scratch160 и L1 fine-tune30 с
переносом из scratch-модели `p080`. Готовая одношаговая `p060`
переиспользуется для сравнения, не для инициализации.

```bash
systemd-run --user --wait --pipe --unit=vit-iterative-p080-p060-prepare \
  --working-directory="$PWD" --setenv=OMP_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=4 \
  --property=MemoryAccounting=yes --property=MemoryHigh=5G --property=MemoryMax=8G \
  --property=MemorySwapMax=0 --property=OOMPolicy=kill \
  "$PWD/.venv/bin/python" -u -m project_rank.vit_iterative
systemd-run --user --wait --pipe --unit=vit-iterative-p080-p060-guarded \
  --working-directory="$PWD" --setenv=OMP_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=4 \
  --property=MemoryAccounting=yes --property=MemoryHigh=5G --property=MemoryMax=8G \
  --property=MemorySwapMax=0 --property=OOMPolicy=kill \
  "$PWD/.venv/bin/python" -u -m project_rank.run_vit_guarded \
  --artifact-dir results/vit/iterative_p080_p060_queue \
  configs/vit/iterative_seed1/step_p080_to_p060/manifest.json
```

Подготовку на непустой каталог не повторять. Ранги и инициализация:
`results/vit/iterative_seed1/step_p080_to_p060/`. Верифицированная сводка:
`reports/data/vit/iterative_p080_to_p060_validation.*`. Другие переходы и
официальный test не входят в очередь.

## Контрольная точка: итеративный переход p060 → p040

Источник — `best.pt` **итеративного scratch `p060`** предыдущего перехода,
не одношаговый `p060` и не fine-tune. Заново считаем ERank на тех же
5 000 validation-изображениях. Цель — 40% параметров полной ViT.
Для нового профиля вновь выполняются scratch160 и L1 fine-tune30;
одношаговый `p040 erank_per_image` берётся из готовой сетки.

```bash
systemd-run --user --wait --pipe --unit=vit-iterative-p060-p040-prepare \
  --working-directory="$PWD" --setenv=OMP_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=4 \
  --property=MemoryAccounting=yes --property=MemoryHigh=5G --property=MemoryMax=8G \
  --property=MemorySwapMax=0 --property=OOMPolicy=kill \
  "$PWD/.venv/bin/python" -u -m project_rank.vit_iterative --target-budget p040
systemd-run --user --wait --pipe --unit=vit-iterative-p060-p040-guarded \
  --working-directory="$PWD" --setenv=OMP_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=4 \
  --property=MemoryAccounting=yes --property=MemoryHigh=5G --property=MemoryMax=8G \
  --property=MemorySwapMax=0 --property=OOMPolicy=kill \
  "$PWD/.venv/bin/python" -u -m project_rank.run_vit_guarded \
  --artifact-dir results/vit/iterative_p060_p040_queue \
  configs/vit/iterative_seed1/step_p060_to_p040/manifest.json
```

Ранги и инициализация: `results/vit/iterative_seed1/step_p060_to_p040/`.
Сводка: `reports/data/vit/iterative_p060_to_p040_validation.*`.
`p040 → p035` и официальный test в эту очередь не входят.

## Контрольная точка: итеративный переход p040 → p035

Источник — `best.pt` итеративного scratch `p040`. ERank пересчитывается
на прежних 5 000 validation-изображениях. Цель — 35% параметров полной
ViT. Сравнение — с одношаговым `p035 erank_per_image`. Если все ширины
совпадут, scratch берётся из готовой сетки и отмечается как переиспользованный;
L1 fine-tune всё равно инициализируется из итеративного scratch `p040`.

```bash
systemd-run --user --wait --pipe --unit=vit-iterative-p040-p035-prepare \
  --working-directory="$PWD" --setenv=OMP_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=4 \
  --property=MemoryAccounting=yes --property=MemoryHigh=5G --property=MemoryMax=8G \
  --property=MemorySwapMax=0 --property=OOMPolicy=kill \
  "$PWD/.venv/bin/python" -u -m project_rank.vit_iterative --target-budget p035
systemd-run --user --wait --pipe --unit=vit-iterative-p040-p035-guarded \
  --working-directory="$PWD" --setenv=OMP_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=4 \
  --property=MemoryAccounting=yes --property=MemoryHigh=5G --property=MemoryMax=8G \
  --property=MemorySwapMax=0 --property=OOMPolicy=kill \
  "$PWD/.venv/bin/python" -u -m project_rank.run_vit_guarded \
  --artifact-dir results/vit/iterative_p040_p035_queue \
  configs/vit/iterative_seed1/step_p040_to_p035/manifest.json
```

Сводка: `reports/data/vit/iterative_p040_to_p035_validation.*`. Официальный
test и остальные диагностики в очередь не входят.

## Диагностика после итеративной цепочки: ранги и скорость

`vit_rank_dynamics` использует epoch 0/1/10/40/80/120/160 и `best.pt`
полной AdamW ViT. На каждом чекпоинте берутся одни и те же первые
1 000 изображений в исходном детерминированном порядке validation seed 1;
их индексы и хеши чекпоинтов сохраняются в JSON. Ранги собираются без
autocast, со статистиками float64 и без CLS. Этот анализ не меняет
основную калибровку на 5 000 изображениях и не требует обучения.

`vit_benchmark` проверяет полную модель, шесть методов и `random_arch1001`
на `p080/p060`, одношаговый ERank per-image на `p035` и три итеративных
scratch-профиля. Модели с одинаковыми ширинами, но другими масками
или режимами обучения, отдельно не замеряются. Режимы: основной
FP32/batch128 (TF32 выключен) и дополнительный FP16/batch1;
по 50 warmup и 200 синхронизированных замеров. Время включает только
инференс с уже размещённым на GPU синтетическим входом, без загрузки данных.
Скорость измеряется только после завершения rank-анализа, без параллельного
обучения или других исследований на GPU. Перед запуском benchmark
требуется не менее 10 ГиБ доступной системной ОЗУ.

```bash
for job in vit_rank_dynamics vit_benchmark; do
  if [[ "$job" == vit_benchmark ]] && \
     ! awk '/^MemAvailable:/ {exit !($2 >= 10*1024*1024)}' /proc/meminfo; then
    echo "Недостаточно доступной ОЗУ для benchmark (нужно 10 ГиБ)."
    break
  fi
  systemd-run --user --wait --pipe --unit="${job//_/-}" \
    --working-directory="$PWD" --setenv=OMP_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=4 \
    --property=MemoryAccounting=yes --property=MemoryHigh=5G --property=MemoryMax=8G \
    --property=MemorySwapMax=0 --property=OOMPolicy=kill \
    "$PWD/.venv/bin/python" -u -m "project_rank.$job" || break
done
```

Если динамика рангов уже завершена, запускается только `vit_benchmark`
с теми же ограничениями; готовые артефакты не перезаписываются.

Данные и графики: `rank_dynamics_validation.*` и `inference_benchmark.*`
в `reports/data/vit/` и `reports/figures/vit/`. Для воспроизведения одного
графика используйте `--plot-from <соответствующий JSON>`. Ни одна команда
не открывает официальный test.

## Фиксация финальной оценки

`configs/vit/final_test/manifest.json` фиксирует всю одношаговую сетку
(112 логических точек и десять random-профилей на бюджет), три полные
baseline, повторы `p060/p050`, фиксированные маски, пары scratch/L1
fine-tune и три итеративных перехода. Уникальные файлы оцениваются один
раз: 154 validation-best и 16 инициализаций до дообучения. Привязки к
сравнениям и SHA-256 конфигураций и чекпоинтов находятся в манифесте.
Диагностики чувствительности, динамики рангов и SGD pilot остаются
validation-only; benchmark использует синтетические данные.

```bash
.venv/bin/python -m project_rank.prepare_vit_final_test --verify
sha256sum configs/vit/final_test/manifest.json
```

Без `--verify` команда может создать манифест в новом месте, но не
перезаписывает готовый. Ни один из этих вызовов не открывает test.
Итоговая очередь должна использовать только этот зафиксированный список
на официальных 10 000 изображениях; test-результаты не меняют архитектуры,
выбор эпох или состав сравнений.

## Финальный прогон и воспроизведение сводки

Со времени фиксации хеш манифеста не изменился. Прогон завершён;
для таблиц и графиков **не нужно повторно оценивать test**. Сводка
считывает только проверенные записи и сопоставляет benchmark по хешу
чекпоинта.

```bash
digest=e2b929760bcb192299ff2be49d4ca232b4df7747cb5e540c8c4712ef1a12e896
.venv/bin/python -m project_rank.vit_final_test_summary --manifest-sha256 "$digest"
```

Историческая команда, которой получены исходные записи (использовать
только для намеренного воспроизведения, с отдельным каталогом):

```bash
digest=e2b929760bcb192299ff2be49d4ca232b4df7747cb5e540c8c4712ef1a12e896
systemd-run --user --wait --pipe --unit=vit-final-test-guarded \
  --working-directory="$PWD" --setenv=OMP_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=4 \
  --property=MemoryAccounting=yes --property=MemoryHigh=5G --property=MemoryMax=8G \
  --property=MemorySwapMax=0 --property=OOMPolicy=kill \
  "$PWD/.venv/bin/python" -u -m project_rank.run_vit_guarded \
  --artifact-dir results/vit/final_test_queue --final-test-sha256 "$digest" \
  configs/vit/final_test/manifest.json
```

Записи: `results/vit/final_test_queue/evaluations/`. Опубликованы
`reports/data/vit/final_test/summary.json` и CSV; в итоговых графиках
`reports/figures/vit/quality_*_test.png` используется официальный test.

## Ограничения текущей реализации

- Ранги и L1/Taylor pilot собраны: 5 000 изображений, 12 блоков;
  все оценки проверены на конечность. Публичная копия рангов:
  `reports/data/vit/rank_analysis_adamw_pilot_seed1/ranks.csv`.
- ViT scaling и условный random-сэмплер реализованы и протестированы.
  Превью архитектур p060 можно построить без обучения:

  ```bash
  .venv/bin/python -m project_rank.build_vit_architectures \
    --config configs/vit/baseline_adamw_pilot.json \
    --ranks reports/data/vit/rank_analysis_adamw_pilot_seed1/ranks.csv \
    --output reports/data/vit/architectures_p060_preview.json \
    --target-param-ratios 0.60
  ```

- В историческом превью только 3 ERank-варианта, uniform и 10 random-профилей.
  Полная p060-сетка включает также L1/Taylor. Manifest/completion
  реализованы для stage D, scratch-сеток, повторов и исследований переноса.
  Чувствительность оценивается отдельной командой без обучения.
- `analyze` для ViT требует `--ranks-only`; отдельный budget builder —
  `build_vit_architectures`, а не старый `build_architectures` ResNet.
- CLI переноса `project_rank.transfer` пока ResNet-only; ViT-функции
  находятся в `vit_transfer.py` и проверяются тестами.
- Offline-динамика рангов и ViT benchmark используют готовые checkpoint.
- Не называть P0/synthetic-проверки завершёнными CIFAR-экспериментами.
