"""
experiment_utils.py — 실험 C, D가 함께 쓰는 도구 모음

- load_class_data: 우리 반 손글씨 폴더를 읽어 MNIST 형식으로 바꾼다 (predict.py의 전처리 사용)
- accuracy_of: 어떤 모델이든 정확도를 같은 방식으로 잰다
- save_results: 결과를 표(CSV)와 막대그래프로 저장한다
"""

import csv
from pathlib import Path

import numpy as np

# predict.py를 먼저 불러온다: 그림 설정(창 없이 저장, 한글 글꼴)이 거기서 정해진다
from predict import IMAGE_EXTS, label_from_name, preprocess  # 전처리는 predict.py와 똑같이
import matplotlib.pyplot as plt

OUTPUT_DIR = Path("outputs")


def load_class_data(folder, threshold=90):
    """우리 반 손글씨 폴더를 읽는다. 파일 이름은 '정답_아무거나.jpg' 규칙을 따른다.

    폴더가 없거나 비어 있으면 (None, None)을 돌려준다. 이때 실험은 MNIST 점수만 잰다.
    """
    folder = Path(folder)
    if not folder.is_dir():
        print(f"※ 우리 반 데이터 폴더({folder})가 없어서 MNIST 시험 점수만 잰다.")
        return None, None

    X, y, skipped = [], [], 0
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        label = label_from_name(path)
        if label is None:
            skipped += 1
            continue
        try:
            x, _ = preprocess(path, threshold)
        except ValueError as e:  # 글씨를 못 찾은 사진은 건너뛰고 알려 준다
            print(f"  건너뜀: {e}")
            skipped += 1
            continue
        X.append(x)
        y.append(label)

    if not X:
        print(f"※ {folder}에 정답 이름이 붙은 사진이 없어서 MNIST 시험 점수만 잰다.")
        return None, None
    print(f"우리 반 데이터: {len(X)}장 (건너뜀 {skipped}장)")
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def accuracy_of(predict_fn, X, y):
    """predict_fn(X)가 돌려준 예측과 정답을 비교해 정확도(%)를 계산한다."""
    if X is None:
        return None
    return float((predict_fn(X) == y).mean() * 100)


def save_results(rows, name, title):
    """rows: [{'조건': ..., 'MNIST 시험(%)': ..., '우리 반(%)': ..., ...}, ...]"""
    OUTPUT_DIR.mkdir(exist_ok=True)

    # 1) 표로 저장 (엑셀에서 열 수 있게 utf-8-sig로 저장)
    csv_path = OUTPUT_DIR / f"{name}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 2) 막대그래프: 조건마다 'MNIST 시험'과 '우리 반' 막대를 나란히
    labels = [r["조건"] for r in rows]
    mnist = [r["MNIST 시험(%)"] for r in rows]
    has_class = all(r["우리 반(%)"] is not None for r in rows)
    pos = np.arange(len(rows))
    width = 0.38 if has_class else 0.6

    fig, ax = plt.subplots(figsize=(1.6 * len(rows) + 2, 4.5))
    bars = ax.bar(pos - (width / 2 if has_class else 0), mnist, width, label="MNIST 시험")
    ax.bar_label(bars, fmt="%.1f", fontsize=9)
    if has_class:
        cls = [r["우리 반(%)"] for r in rows]
        bars = ax.bar(pos + width / 2, cls, width, label="우리 반")
        ax.bar_label(bars, fmt="%.1f", fontsize=9)
    ax.set_xticks(pos, labels)
    ax.set_ylabel("정확도 (%)")
    ax.set_ylim(0, 105)
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    png_path = OUTPUT_DIR / f"{name}.png"
    fig.savefig(png_path)
    plt.close(fig)

    # 3) 터미널에도 표로 출력
    print("\n" + " | ".join(rows[0].keys()))
    for r in rows:
        print(" | ".join("-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v)) for v in r.values()))
    print(f"\n저장: {csv_path}, {png_path}")
