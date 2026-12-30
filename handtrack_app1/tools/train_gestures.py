#!/usr/bin/env python3
"""Сбор датасета и обучение MLP-классификатора жестов.

Зачем: эвристика fingers_up() ломается при повороте кисти и у разных людей.
Классификатор на нормализованных landmark'ах (инвариантных к сдвигу, масштабу
и повороту) точнее и настраивается под конкретного пользователя за пару минут.

    python tools/train_gestures.py collect --label draw   # запись примеров
    python tools/train_gestures.py train                  # обучение
    python tools/train_gestures.py eval                   # матрица ошибок

Инференс потом идёт на Rust с NumPy-fallback — torch в рантайме не нужен.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from handtrack.config import Config          # noqa: E402
from handtrack.gestures import GESTURE_ORDER  # noqa: E402
from handtrack.tracking import HandTracker    # noqa: E402

DATA = ROOT / "data" / "gestures.npz"


def collect(label: str, count: int, cfg: Config) -> None:
    tracker = HandTracker(cfg)
    cap = cv2.VideoCapture(int(cfg.get("camera.index", 0)))
    feats: list[np.ndarray] = []
    t0 = time.perf_counter()
    print(f"Показывайте жест '{label}'. Меняйте наклон и поворот кисти. ESC — стоп.")
    while len(feats) < count:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        hands = tracker.process(frame, int((time.perf_counter() - t0) * 1000))
        if hands:
            feats.append(hands[0].normalized())
            pts = hands[0].landmarks[:, :2].astype(int)
            for p in pts:
                cv2.circle(frame, tuple(p), 3, (0, 255, 0), -1)
        cv2.putText(frame, f"{label}: {len(feats)}/{count}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.imshow("collect", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release()
    cv2.destroyAllWindows()
    tracker.close()

    X = np.array(feats, dtype=np.float32)
    y = np.array([label] * len(X))
    DATA.parent.mkdir(parents=True, exist_ok=True)
    if DATA.exists():
        old = np.load(DATA, allow_pickle=True)
        X = np.vstack([old["X"], X])
        y = np.concatenate([old["y"], y])
    np.savez_compressed(DATA, X=X, y=y)
    print(f"Сохранено {len(feats)} примеров. Всего в датасете: {len(X)}")


def train(cfg: Config, hidden: int = 64, epochs: int = 400) -> None:
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier

    if not DATA.exists():
        print("Нет данных. Сначала: python tools/train_gestures.py collect --label draw")
        return
    d = np.load(DATA, allow_pickle=True)
    X, y = d["X"].astype(np.float32), d["y"]
    labels = sorted(set(y.tolist()))
    print(f"{len(X)} примеров, классы: {labels}")

    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-6
    Xn = (X - mean) / std
    Xtr, Xte, ytr, yte = train_test_split(Xn, y, test_size=0.2, random_state=0, stratify=y)

    clf = MLPClassifier(hidden_layer_sizes=(hidden,), max_iter=epochs,
                        random_state=0, early_stopping=True)
    clf.fit(Xtr, ytr)
    print(f"train acc {clf.score(Xtr, ytr):.3f}   test acc {clf.score(Xte, yte):.3f}")

    order = list(clf.classes_)
    out = ROOT / cfg.get("gestures.ml_model_path", "models/gesture_mlp.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        w1=clf.coefs_[0].astype(np.float32), b1=clf.intercepts_[0].astype(np.float32),
        w2=clf.coefs_[1].astype(np.float32), b2=clf.intercepts_[1].astype(np.float32),
        mean=mean.astype(np.float32), std=std.astype(np.float32),
        labels=np.array(order),
    )
    print(f"Модель сохранена: {out}")


def evaluate() -> None:
    from sklearn.metrics import classification_report

    if not DATA.exists():
        print("Нет данных.")
        return
    d = np.load(DATA, allow_pickle=True)
    X, y = d["X"].astype(np.float32), d["y"]
    from handtrack.gestures import MLPGestureClassifier
    cfg = Config.load("config.yaml")
    model = MLPGestureClassifier(ROOT / cfg.get("gestures.ml_model_path", "models/gesture_mlp.npz"))
    pred = [model.predict(x)[0] for x in X]
    print(classification_report(y, pred))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--label", required=True, choices=GESTURE_ORDER)
    c.add_argument("--count", type=int, default=200)
    t = sub.add_parser("train")
    t.add_argument("--hidden", type=int, default=64)
    t.add_argument("--epochs", type=int, default=400)
    sub.add_parser("eval")
    args = ap.parse_args()

    cfg = Config.load("config.yaml")
    if args.cmd == "collect":
        collect(args.label, args.count, cfg)
    elif args.cmd == "train":
        train(cfg, hidden=args.hidden, epochs=args.epochs)
    else:
        evaluate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
