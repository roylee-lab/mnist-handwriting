"""
experiment_d.py — 실험 D: 학습 사진을 일부러 '흐트러뜨려' 보여 주면 우리 반 글씨를 더 잘 읽을까?

데이터 늘리기(증강): MNIST 학습 사진을 살짝 돌리고, 밀고, 굵기를 바꾼 사본을 만들어 학습에 추가한다.
  "세상의 글씨는 MNIST보다 훨씬 제각각이니, 그 다양함을 미리 보여 주자"는 아이디어.

바꾸는 것: 사본을 만드는 방법 하나 (없음 / 회전 / 이동 / 굵기 / 전부)
고정하는 것: 모델(다층 신경망, 같은 설정), 학습 사진 수, 시험 데이터, 전처리, 난수

공정한 비교를 위한 장치:
  증강 조건은 '원본 + 증강 사본'으로 학습 사진이 2배가 된다.
  '없음' 조건도 '원본 + 원본 복사본'으로 2배를 맞춘다.
  그래야 차이가 '사진 수'가 아니라 '사진의 다양성' 때문이라고 말할 수 있다.

실행:   uv run experiment_d.py
빠르게: uv run experiment_d.py --train-size 10000
"""

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from sklearn.neural_network import MLPClassifier

from experiment_utils import OUTPUT_DIR, accuracy_of, load_class_data, save_results
from train import load_mnist

CONDITIONS = ["없음", "회전", "이동", "굵기", "전부"]


def augment_one(img, kind, rng):
    """28×28 사진 한 장을 kind 방식으로 바꾼 사본을 만든다."""
    if kind in ("회전", "전부"):
        # -15도 ~ +15도 사이로 돌리기. 너무 크게 돌리면 6과 9가 헷갈리니 작게.
        img = ndimage.rotate(img, rng.uniform(-15, 15), reshape=False, order=1)
    if kind in ("이동", "전부"):
        # 위아래·좌우로 -3 ~ +3칸 밀기. 전처리가 완벽하지 않아 생기는 위치 오차를 흉내 낸다.
        dy, dx = rng.integers(-3, 4, size=2)
        img = ndimage.shift(img, (dy, dx), order=0, mode="constant")
    if kind in ("굵기", "전부"):
        # 반은 굵게(팽창), 반은 가늘게(침식). 펜 굵기 차이를 흉내 낸다.
        if rng.random() < 0.5:
            img = ndimage.grey_dilation(img, size=(2, 2))
        else:
            img = ndimage.grey_erosion(img, size=(2, 2))
    return np.clip(img, 0, 1)


def make_training_set(X, y, kind, rng):
    """원본 + 사본으로 학습 세트를 만든다. '없음'이면 사본 = 원본 그대로."""
    imgs = X.reshape(-1, 28, 28)
    if kind == "없음":
        copies = imgs.copy()
    else:
        copies = np.stack([augment_one(im, kind, rng) for im in imgs])
    X_new = np.concatenate([imgs, copies]).reshape(-1, 784).astype(np.float32)
    y_new = np.concatenate([y, y])
    return X_new, y_new


def save_examples(X, path, rng):
    """같은 사진 6장에 각 증강을 적용한 모습을 표로 저장한다. 증강이 너무 심하지 않은지 눈으로 확인."""
    fig, axes = plt.subplots(len(CONDITIONS), 6, figsize=(7, 6.5))
    for r, kind in enumerate(CONDITIONS):
        for c in range(6):
            img = X[c].reshape(28, 28)
            if kind != "없음":
                img = augment_one(img, kind, rng)
            axes[r, c].imshow(img, cmap="gray")
            axes[r, c].axis("off")
        axes[r, 0].set_title(kind, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="실험 D: 데이터 늘리기")
    parser.add_argument("--train-size", type=int, default=60000)
    parser.add_argument("--class-dir", default="class_data/B")
    parser.add_argument("--threshold", type=int, default=90)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)
    X_train, y_train, X_test, y_test = load_mnist()
    X_train, y_train = X_train[: args.train_size], y_train[: args.train_size]
    X_class, y_class = load_class_data(args.class_dir, args.threshold)

    save_examples(X_train, OUTPUT_DIR / "experiment_d_examples.png", np.random.default_rng(0))
    print("증강 예시 저장: outputs/experiment_d_examples.png  ← 먼저 열어서 확인하기")

    rows = []
    for i, kind in enumerate(CONDITIONS, 1):
        print(f"\n[{i}/{len(CONDITIONS)}] 조건 '{kind}': 학습 세트 만드는 중...")
        rng = np.random.default_rng(42)  # 조건마다 같은 난수에서 출발
        X_aug, y_aug = make_training_set(X_train, y_train, kind, rng)

        print(f"  학습 사진 {len(X_aug)}장으로 다층 신경망 학습 중...")
        mlp = MLPClassifier(hidden_layer_sizes=(128,), max_iter=20, random_state=42)
        t = time.time()
        mlp.fit(X_aug, y_aug)
        train_seconds = time.time() - t

        mnist_acc = accuracy_of(mlp.predict, X_test, y_test)
        class_acc = accuracy_of(mlp.predict, X_class, y_class)
        rows.append(
            {
                "조건": kind,
                "MNIST 시험(%)": mnist_acc,
                "우리 반(%)": class_acc,
                "학습 시간(초)": round(train_seconds, 1),
            }
        )
        print(f"  MNIST {mnist_acc:.2f}%" + ("" if class_acc is None else f" / 우리 반 {class_acc:.2f}%"))

    save_results(rows, "experiment_d", "실험 D: 데이터 늘리기 방법별 정확도 (다층 신경망)")


if __name__ == "__main__":
    main()
