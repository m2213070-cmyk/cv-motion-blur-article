# Воспроизведение эксперимента POT‑280

Использовались Python 3.12, OpenCV 5.1.0, PyTorch 2.15.0+cpu, NumPy, tqdm и Matplotlib. Исходные видеозаписи и разметку скачайте со страницы POT‑280. Архивы организованы по объектам. Для основного прогона использованы AVI с суффиксами _1, _2 и _3, а для геометрии файлы *_gt_points.txt.

- POT‑280 https://liangp.github.io/data/pot280/
- SuperPoint и веса https://github.com/magicleap/SuperPointPretrainedNetwork/tree/1fda796
- XFeat и веса https://github.com/verlab/accelerated_features/tree/e92685f

Запустите расчёт из каталога pot280. Пример для одного объекта

```bash
python cv_pot_main.py V01/*.avi --annotations annotation --superpoint SuperPointPretrainedNetwork --xfeat accelerated_features --step 8 --pairs-per-video 12 --output results/V01.csv
```

В каталоге V01 для этого примера должны находиться только три видео V01_1.avi, V01_2.avi и V01_3.avi. Повторите запуск для остальных объектов с отдельным файлом результатов на каждый объект.

Объединить результаты и построить график можно командой

```bash
python cv_pot_summarize.py results/*.csv --annotations annotation --output-dir summary
```

Первый кадр каждого видео имеет индекс 0. Пары идентифицируются тройкой video, reference_frame, target_frame. Четыре условия смаза и три метода дают 12 измерений для каждой пары. В итоговый процент успеха входят все пары, включая случаи без валидной гомографии.

При запуске с параметром --annotations создаётся файл cv_pot_pairs.csv. Он содержит номера выбранных кадров и исходные координаты углов. Для расчёта они переводятся в координаты уменьшенных кадров. Изображения извлекаются из исходных AVI при повторном прогоне.
