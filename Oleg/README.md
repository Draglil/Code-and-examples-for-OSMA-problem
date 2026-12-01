# Генераторы графов OSMA


```bash
python3 -m pip install -r Oleg/requirements.txt
python3 Oleg/generate_encoder_decoder.py
python3 Oleg/generate_rnn.py
```

`--depth` задаёт число уровней энкодера и декодера. На схеме энкодер идёт вниз слева, декодер — вверх справа. Горизонтальные стрелки показывают обходные связи.

`--rnn-steps` задаёт число шагов развёртки RNN. 


Без параметров каждый скрипт создаёт примеры на 1, 6 и 36 уровней или шагов.

CSV для решателя и схемы PNG сохраняются в `Oleg/graph_examples/`. Другую папку можно указать через `--output`.
