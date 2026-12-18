# handtrack

Гибридное приложение отслеживания рук: Python управляет камерой, MediaPipe и
интерфейсом, а горячие численные ядра выполняются на Rust.

Основной проект находится в `handtrack_app1/`. Сборка native-модуля и полный
описание запуска — в [`handtrack_app1/README.md`](handtrack_app1/README.md).

```bash
cd handtrack_app1
python tools/build_rust.py
python main.py
```

Без собранной Rust-библиотеки приложение автоматически использует исходную
Python/NumPy-реализацию. Отключить Rust явно можно через `HANDTRACK_RUST=0`.
