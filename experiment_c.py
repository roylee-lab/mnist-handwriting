"""
experiment_c.py — 실험 C: 모델 종류에 따라 '실험실 점수'와 '현실 점수'의 차이가 달라질까?

바꾸는 것: 모델 종류 하나 (최근접 이웃 / 다층 신경망 / 합성곱 신경망)
고정하는 것: 학습 데이터(MNIST 학습용), 시험 데이터(MNIST 시험용 + 우리 반 그룹 B), 전처리 방법, 난수

실행:        uv run experiment_c.py
빠르게:      uv run experiment_c.py --train-size 10000
우리 반 폴더: uv run experiment_c.py --class-dir class_data/B   (기본값이 class_data/B)

합성곱 신경망은 텐서플로가 있을 때만 돌린다:  uv add tensorflow
"""

import argparse
import time

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from experiment_utils import accuracy_of, load_class_data, save_results
from train import load_mnist


def build_cnn():
    """합성곱 신경망: 작은 3×3 창(필터)을 사진 위로 미끄러뜨리며 선·곡선 같은 모양을 찾는다.

    구조 (위에서 아래로 사진이 지나간다)
      합성곱 32개 필터 → 크기 절반으로 줄이기 → 합성곱 64개 필터 → 크기 절반으로 줄이기
      → 한 줄로 펴기 → 일부 연결 끄기(외우기 방지) → 숫자 10개의 확률
    """
    from tensorflow import keras

    keras.utils.set_random_seed(42)  # 난수 고정
    model = keras.Sequential(
        [
            keras.Input(shape=(28, 28, 1)),  # 28×28, 흑백 1채널
            keras.layers.Conv2D(32, kernel_size=3, activation="relu"),
            keras.layers.MaxPooling2D(pool_size=2),
            keras.layers.Conv2D(64, kernel_size=3, activation="relu"),
            keras.layers.MaxPooling2D(pool_size=2),
            keras.layers.Flatten(),
            keras.layers.Dropout(0.5),  # 학습 중 절반의 연결을 무작위로 꺼서 특정 칸에만 의존하지 않게 함
            keras.layers.Dense(10, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )
    return model


def main():
    parser = argparse.ArgumentParser(description="실험 C: 모델 비교")
    parser.add_argument("--train-size", type=int, default=60000)
    parser.add_argument("--class-dir", default="class_data/B")
    parser.add_argument("--threshold", type=int, default=90)
    parser.add_argument("--epochs", type=int, default=5, help="합성곱 신경망 학습 바퀴 수")
    args = parser.parse_args()

    X_train, y_train, X_test, y_test = load_mnist()
    X_train, y_train = X_train[: args.train_size], y_train[: args.train_size]
    X_class, y_class = load_class_data(args.class_dir, args.threshold)

    rows = []

    def record(name, predict_fn, train_seconds):
        start = time.time()
        mnist_acc = accuracy_of(predict_fn, X_test, y_test)
        pred_seconds = time.time() - start
        class_acc = accuracy_of(predict_fn, X_class, y_class)
        gap = None if class_acc is None else mnist_acc - class_acc
        rows.append(
            {
                "조건": name,
                "MNIST 시험(%)": mnist_acc,
                "우리 반(%)": class_acc,
                "격차(%p)": gap,
                "학습 시간(초)": round(train_seconds, 1),
                "MNIST 예측 시간(초)": round(pred_seconds, 1),
            }
        )
        print(f"[{name}] MNIST {mnist_acc:.2f}%"
              + ("" if class_acc is None else f" / 우리 반 {class_acc:.2f}%"))

    # 1) 최근접 이웃
    print("\n[1/3] 최근접 이웃 학습·평가 중...")
    knn = KNeighborsClassifier(n_neighbors=3, n_jobs=-1)
    t = time.time()
    knn.fit(X_train, y_train)
    record("최근접 이웃", knn.predict, time.time() - t)

    # 2) 다층 신경망 (train.py와 같은 설정)
    print("\n[2/3] 다층 신경망 학습 중...")
    mlp = MLPClassifier(hidden_layer_sizes=(128,), max_iter=20, random_state=42)
    t = time.time()
    mlp.fit(X_train, y_train)
    record("다층 신경망", mlp.predict, time.time() - t)

    # 3) 합성곱 신경망 (텐서플로가 있을 때만)
    try:
        import tensorflow  # noqa: F401
    except ImportError:
        print("\n[3/3] 텐서플로가 없어서 합성곱 신경망은 건너뜀 (uv add tensorflow)")
    else:
        print(f"\n[3/3] 합성곱 신경망 학습 중... ({args.epochs}바퀴)")
        cnn = build_cnn()
        t = time.time()
        # 합성곱은 사진을 28×28 모양 그대로 받는다 (784 한 줄이 아니라)
        cnn.fit(X_train.reshape(-1, 28, 28, 1), y_train,
                epochs=args.epochs, batch_size=128, verbose=2)
        train_seconds = time.time() - t

        def cnn_predict(X):
            proba = cnn.predict(X.reshape(-1, 28, 28, 1), verbose=0)
            return np.argmax(proba, axis=1)  # 확률이 가장 높은 숫자

        record("합성곱 신경망", cnn_predict, train_seconds)

    save_results(rows, "experiment_c", "실험 C: 모델별 MNIST 점수와 우리 반 점수")


if __name__ == "__main__":
    main()
