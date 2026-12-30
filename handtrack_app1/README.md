# Бесконтактное управление ПК жестами рук

Веб-камера → MediaPipe находит руку → распознаётся жест → выполняется
действие: движение курсора, клик, клавиша, горячая комбинация, прокрутка
или команда ОС. Всё настраивается в `config.yaml`, раздел `actions`.

```
python main.py                      # камера 0, реальные действия
python main.py --dry-run            # ничего не нажимать: только лог команд
python main.py --source clip.mp4    # проверка на видеофайле
python main.py --list-actions       # показать карту жестов и выйти
```

Окно предпросмотра — только статус (жест, последнее действие, курсор);
отключается `control.preview: false` или `--no-preview`.

---

## Установка

```bash
pip install -r requirements.txt
```

`requirements.txt` уже включает `pyautogui`. Режим `control.backend: auto`
выбирает настоящий бэкенд по ОС и проверяет его при старте:

| Среда | Что произойдёт |
|---|---|
| Windows | pyautogui (переменные DISPLAY не нужны); если пакета нет — встроенный Win32-бэкенд |
| macOS | pyautogui; в настройках может понадобиться разрешение Accessibility для терминала/Python |
| Linux (X11) | pyautogui, при его отсутствии — xdotool (`apt install xdotool`) |
| Linux (Wayland) | Нужна X11/Xorg-сессия: pyautogui/xdotool не двигают курсор в чистом Wayland |

Если настоящий бэкенд недоступен, приложение запустится в `dry_run`, но
громко сообщит об этом в терминале и покажет «СУХОЙ ЗАПУСК» в окне: жесты
будут распознаваться, а курсор и клавиши ОС меняться не будут. В строке
запуска должен быть настоящий бэкенд (`backend=pyautogui` или на Windows
`backend=win32`) и слово `УПРАВЛЕНИЕ`.

Модель `models/hand_landmarker.task` уже в репозитории. Если её нет,
скачайте:

```bash
curl -L -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

Численные ядра (фильтры, признаки кисти, MLP, адаптивная частота детекции)
выполняются на Rust, если собран native-модуль:

```bash
python tools/build_rust.py     # нужен cargo/rustc, внешних crates нет
HANDTRACK_RUST=0 python main.py   # принудительно Python/NumPy-версия
```

Без Rust-библиотеки всё работает на тех же Python-реализациях.

---

## Жесты и действия по умолчанию

| Жест | Действие |
|---|---|
| Указательный (`point`) | курсор за кончиком пальца |
| Щипок (`pinch`) | клик левой кнопкой |
| Два пальца (`two`) | клавиша `→` |
| Три пальца (`three`) | клавиша `←` |
| «Рога» (`horns`): подняты указательный и мизинец, средний и безымянный согнуты | Ctrl+C |
| «Телефон/шака» (`shaka`): подняты большой палец и мизинец, остальные согнуты | Ctrl+V |
| Ладонь, кулак, «окей» | без действия (кулак зарезервирован под паузу) |

Типы действий: `none`, `cursor`, `click`, `double_click`, `right_click`,
`key` (`key`), `hotkey` (`keys`), `scroll` (`direction`, `amount`),
`command` (`cmd`), `toggle_pause`. Короткая запись тоже поддерживается:
`key:right`, `hotkey:ctrl+c`, `command:...`.

```yaml
actions:
  pinch: {type: click}
  two:   {type: key, key: right}
  horns: {type: hotkey, keys: [ctrl, c]}
  ok:    {type: scroll, direction: down, amount: 5}
```

`command` выполняется через shell — прописывайте только доверенные команды.

---

## Безопасность

- `--dry-run` (или `control.enabled: false`) — действия только пишутся в лог.
- **Пауза жестом:** удержание `control.pause_gesture` (по умолчанию кулак)
  `pause_hold_sec` секунд ставит/снимает паузу без клавиатуры.
- Срабатывание — по фронту жеста (`trigger: edge`) или после удержания
  (`trigger: hold`, `hold_frames` кадров); между повторами одного жеста —
  `cooldown_sec`.
- Курсор не прыгает при «телепорте» руки, есть мёртвая зона.
- Клавиша **P** в окне предпросмотра — пауза; **Q**/**ESC** — выход.
  Для pyautogui дополнительно включён failsafe: движение мыши в угол экрана
  аварийно останавливает приложение.

---

## Конфигурация (`config.yaml`)

Все ключи совпадают с дефолтами в `handtrack/config.py` (проверяется тестом):

- `camera.*` — индекс/источник, разрешение, MJPG, зеркало, экспозиция;
- `tracking.*` — модель, уверенность детекции, поток детекции, рука в кадре;
- `smoothing.*` — 1-Euro фильтр и порог «телепорта»;
- `gestures.*` — дебаунс, гистерезис щипка, опциональный MLP-классификатор;
- `control.*` — включённость, бэкенд, рука управления, триггер, пауза,
  предпросмотр и параметры курсора;
- `actions.*` — карта «жест → действие»;
- `log.file` — JSONL-журнал срабатываний; `perf.*` — адаптивная частота
  детекции при нехватке скорости.

---

## Клавиши предпросмотра

`P` пауза · `M` зеркало · `S` сохранить журнал (`output/control_*.json`) ·
`H` справка · `Q`/`ESC` выход.

---

## Обучение своего MLP

Эвристики покрывают базовые жесты; свой классификатор по 63 признакам кисти
учится на собственных примерах:

```bash
python tools/train_gestures.py collect point 200   # собрать примеры с камеры
python tools/train_gestures.py collect pinch 200
python tools/train_gestures.py train --epochs 400  # запишет gestures.ml_model_path
python tools/train_gestures.py eval
```

---

## Тесты

```bash
python -m pytest tests/
```

Тесты не требуют камеры и не выполняют реальные действия ОС
(`DryRunBackend`); Rust-тесты запускаются только с собранной библиотекой.
