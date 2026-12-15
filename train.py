"""
train.py — MNIST 손글씨 숫자로 인식 모델을 학습시키는 프로그램

실행:  uv run train.py
빠르게 시험할 때:  uv run train.py --train-size 10000

하는 일
  1. MNIST(숫자 손글씨 7만 장)를 내려받는다. 처음 한 번만 받고, 그다음부터는 저장된 파일을 쓴다.
  2. 학습용 6만 장 / 시험용 1만 장으로 나눈다.
  3. 두 가지 모델을 학습시킨다.
       - 최근접 이웃(KNN): 새 사진과 가장 비슷한 학습 사진 k장을 찾아 다수결로 정한다.
       - 다층 신경망(MLP): 784개 밝기값 → 숨은 층 128칸 → 숫자 10개의 점수
  4. 시험용 1만 장으로 정확도를 재고, 혼동 행렬 그림을 저장한다.
  5. 모델을 models/ 폴더에 저장한다. predict.py가 이 파일을 불러 쓴다.
"""

import argparse
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 그림을 파일로만 저장한다
import matplotlib.pyplot as plt

from matplotlib import font_manager

# 그림 제목에 한글을 쓰기 위한 글꼴 설정: 컴퓨터에 있는 한글 글꼴 하나를 골라 쓴다
# (윈도우: 맑은 고딕, 맥: 애플고딕, 리눅스: 나눔고딕)
_installed = {f.name for f in font_manager.fontManager.ttflist}
for _name in ["Malgun Gothic", "AppleGothic", "NanumGothic"]:
    if _name in _installed:
        plt.rcParams["font.family"] = _name
        break
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")


def load_mnist():
    """MNIST를 불러와 (학습 사진, 학습 정답, 시험 사진, 시험 정답)으로 돌려준다.

    사진 한 장 = 28×28 = 784개의 밝기값(0=검정 바탕, 255=흰 글씨).
    X의 모양은 (70000, 784): 사진 7만 장이 한 줄에 784개 숫자로 펼쳐져 있다.
    """
    print("MNIST 불러오는 중... (처음 한 번은 1~2분 걸릴 수 있음)")
    X, y = fetch_openml(
        "mnist_784", version=1, as_frame=False, parser="auto", return_X_y=True
    )
    # 0~255를 0~1로 바꾼다. 신경망은 입력 숫자가 작고 고르게 있을 때 학습이 안정적이다.
    X = (X / 255.0).astype(np.float32)
    # 정답이 문자 '5'로 들어 있어서 정수 5로 바꾼다.
    y = y.astype(np.int64)
    # MNIST는 원래 앞 6만 장이 학습용, 뒤 1만 장이 시험용으로 정해져 있다.
    return X[:60000], y[:60000], X[60000:], y[60000:]


def save_samples(X, y, path):
    """학습 사진 25장을 정답과 함께 그림으로 저장한다. 데이터가 어떻게 생겼는지 눈으로 확인하는 용도."""
    fig, axes = plt.subplots(5, 5, figsize=(6, 6))
    for ax, img, label in zip(axes.flat, X[:25], y[:25]):
        ax.imshow(img.reshape(28, 28), cmap="gray")  # 784개 숫자를 다시 28×28로 접는다
        ax.set_title(str(label))
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def evaluate(name, model, X_test, y_test):
    """시험 사진으로 정확도를 재고, 혼동 행렬을 저장한다."""
    start = time.time()
    pred = model.predict(X_test)
    elapsed = time.time() - start
    acc = accuracy_score(y_test, pred)
    print(f"[{name}] 시험 정확도: {acc * 100:.2f}%  (예측에 {elapsed:.1f}초)")

    # 혼동 행렬: 세로 = 실제 정답, 가로 = 모델의 예측.
    # 대각선 밖의 칸에 숫자가 크면 그 두 숫자를 자주 헷갈린다는 뜻이다.
    fig, ax = plt.subplots(figsize=(7, 7))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, colorbar=False)
    ax.set_title(f"{name} 혼동 행렬 (정확도 {acc * 100:.2f}%)")
    fig.savefig(OUTPUT_DIR / f"confusion_{name}.png")
    plt.close(fig)
    return acc


def main():
    parser = argparse.ArgumentParser(description="MNIST로 숫자 인식 모델 학습")
    parser.add_argument(
        "--train-size", type=int, default=60000,
        help="학습에 쓸 사진 수 (기본 60000, 빠르게 시험하려면 10000)",
    )
    parser.add_argument("--k", type=int, default=3, help="최근접 이웃에서 참고할 이웃 수")
    args = parser.parse_args()

    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    X_train, y_train, X_test, y_test = load_mnist()
    X_train, y_train = X_train[: args.train_size], y_train[: args.train_size]
    print(f"학습 사진 {len(X_train)}장, 시험 사진 {len(X_test)}장")
    save_samples(X_train, y_train, OUTPUT_DIR / "mnist_samples.png")
    print("데이터 미리보기 저장: outputs/mnist_samples.png")

    # ---------- 모델 1: 최근접 이웃 ----------
    # fit은 사실상 '학습 사진을 전부 외워 두기'라서 금방 끝난다.
    # 대신 예측할 때 새 사진 하나를 학습 사진 전부와 비교하므로 예측이 느리다.
    print(f"\n[최근접 이웃] k={args.k} 학습 중...")
    knn = KNeighborsClassifier(n_neighbors=args.k, n_jobs=-1)  # n_jobs=-1: CPU 코어를 모두 사용
    knn.fit(X_train, y_train)
    evaluate("knn", knn, X_test, y_test)
    joblib.dump(knn, MODEL_DIR / "knn.joblib", compress=3)

    # ---------- 모델 2: 다층 신경망 ----------
    # 784개 입력 → 숨은 층 128칸 → 출력 10칸(0~9 각각의 점수).
    # 학습 = 틀린 만큼 연결 강도(가중치)를 조금씩 고치기를 반복하는 것.
    # verbose=True라서 한 바퀴(에폭)마다 '손실(loss)'이 출력된다. 손실이 줄어들면 배우고 있다는 뜻.
    print("\n[다층 신경망] 학습 중... (손실 값이 줄어드는지 지켜보기)")
    mlp = MLPClassifier(
        hidden_layer_sizes=(128,),
        max_iter=20,          # 학습 데이터를 20바퀴 본다
        random_state=42,      # 난수 고정: 다시 돌려도 같은 결과가 나오게
        verbose=True,
    )
    start = time.time()
    mlp.fit(X_train, y_train)
    print(f"학습에 {time.time() - start:.1f}초")
    evaluate("mlp", mlp, X_test, y_test)
    joblib.dump(mlp, MODEL_DIR / "mlp.joblib")

    print("\n저장 완료: models/knn.joblib, models/mlp.joblib")
    print("혼동 행렬: outputs/confusion_knn.png, outputs/confusion_mlp.png")


if __name__ == "__main__":
    main()
