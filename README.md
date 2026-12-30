# handtrack

Бесконтактное управление ПК жестами рук: веб-камера, MediaPipe и численные
ядра на Rust (с Python-fallback), а действия ОС — через pyautogui/xdotool
или безопасный dry-run.

Основной проект находится в `handtrack_app1/`. Полное описание — в
[`handtrack_app1/README.md`](handtrack_app1/README.md).

```bash
cd handtrack_app1
pip install -r requirements.txt
python main.py --dry-run      # безопасная проверка без реальных действий
python main.py                # управление ПК жестами
```

Без собранной Rust-библиотеки приложение автоматически использует исходную
Python/NumPy-реализацию. Отключить Rust явно можно через `HANDTRACK_RUST=0`.
