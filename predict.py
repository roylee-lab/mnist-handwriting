"""
predict.py — 학습된 모델로 친구의 손글씨 사진을 인식하는 프로그램

사진 한 장:   uv run predict.py images/7_test.jpg
폴더 전체:    uv run predict.py images/
모델 고르기:  uv run predict.py images/ --model knn      (기본은 mlp)
전처리 끄기:  uv run predict.py images/ --raw            (실험 A: 크기만 28×28로 줄임)

파일 이름 규칙: '정답_아무거나.확장자'  (예: 7_s03_1.jpg = 정답이 7인 사진)
  이름이 숫자로 시작하면 정답으로 보고 정확도를 계산한다. 아니면 예측만 한다.

사진 준비: 흰 종이에 검은 펜으로 숫자 하나를 쓰고, 숫자 하나만 보이게 찍거나 잘라 둔다.
"""

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from matplotlib import font_manager

# 그림 제목에 한글을 쓰기 위한 글꼴 설정: 컴퓨터에 있는 한글 글꼴 하나를 골라 쓴다
# (윈도우: 맑은 고딕, 맥: 애플고딕, 리눅스: 나눔고딕)
_installed = {f.name for f in font_manager.fontManager.ttflist}
for _name in ["Malgun Gothic", "AppleGothic", "NanumGothic"]:
    if _name in _installed:
        plt.rcParams["font.family"] = _name
        break
plt.rcParams["axes.unicode_minus"] = False

MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


# ---------------------------------------------------------------------------
# 전처리: 종이 사진을 MNIST와 같은 모양으로 맞추기
# MNIST 사진의 규칙: 28×28, 검은 바탕에 흰 글씨, 글씨는 20×20 안에 들어가게 줄인 뒤
# 글씨의 무게중심이 사진 한가운데 오도록 놓여 있다. 이 규칙을 그대로 따라 한다.
# ---------------------------------------------------------------------------
def preprocess(path, threshold=90):
    """사진 파일을 MNIST 형식(784개 숫자, 0~1)으로 바꾼다.

    단계별 중간 결과도 함께 돌려줘서, 어디서 문제가 생기는지 그림으로 확인할 수 있게 한다.
    """
    steps = {}

    # 1) 흑백으로 바꾸기: 색 정보는 필요 없고 밝기만 쓴다. (0=검정, 255=흰색)
    img = np.array(Image.open(path).convert("L"), dtype=np.uint8)
    steps["1 흑백"] = img

    # 2) 색 뒤집기: 종이 사진은 '흰 바탕 검은 글씨', MNIST는 '검은 바탕 흰 글씨'.
    img = 255 - img
    steps["2 반전"] = img

    # 3) 잡티 지우기: 종이 그림자·얼룩은 뒤집으면 어두운 회색이 된다.
    #    기준(threshold)보다 어두운 곳은 전부 0(바탕)으로 만든다.
    img = img.copy()
    img[img < threshold] = 0
    steps["3 잡티 제거"] = img

    # 4) 글씨가 있는 부분만 잘라내기: 0이 아닌 칸이 있는 행과 열의 범위를 찾는다.
    rows = np.where(img.max(axis=1) > 0)[0]
    cols = np.where(img.max(axis=0) > 0)[0]
    if len(rows) == 0:
        raise ValueError(f"{path}: 글씨를 찾지 못함 (threshold를 낮춰 보기)")
    img = img[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    steps["4 자르기"] = img

    # 5) 긴 쪽이 20칸이 되도록 줄이기 (가로세로 비율 유지).
    #    1처럼 가는 숫자를 억지로 정사각형으로 늘리면 모양이 망가지기 때문이다.
    h, w = img.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    img = np.array(Image.fromarray(img).resize((new_w, new_h), Image.LANCZOS))

    # 6) 밝기 맞추기: 크게 줄이면 가는 펜 자국이 흐려진다. 가장 밝은 점을 255로 늘린다.
    if img.max() > 0:
        img = (img.astype(np.float32) * (255.0 / img.max())).astype(np.uint8)
    steps["5 20칸 축소"] = img

    # 7) 28×28 검은 바탕 가운데 붙이기
    canvas = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = img

    # 8) 무게중심을 한가운데(14, 14)로 옮기기.
    #    무게중심 = 밝은 점들의 평균 위치. MNIST도 이 방식으로 정렬되어 있다.
    cy, cx = ndimage.center_of_mass(canvas)
    canvas = ndimage.shift(canvas, (14 - cy, 14 - cx), order=1, mode="constant")
    canvas = np.clip(canvas, 0, 255)
    steps["6 28×28 정렬"] = canvas

    # 9) 0~255 → 0~1, 그리고 28×28을 784개 한 줄로 펼치기 (학습 때와 똑같이)
    return (canvas / 255.0).astype(np.float32).reshape(784), steps


def raw_resize(path):
    """실험 A용: 전처리 없이 크기만 28×28로 줄인다. (반전·자르기·정렬 없음)"""
    img = Image.open(path).convert("L").resize((28, 28), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32)
    return (arr / 255.0).reshape(784), {"raw 28×28": arr}


# ---------------------------------------------------------------------------
# 그림 저장
# ---------------------------------------------------------------------------
def save_steps(steps, title, path):
    """전처리 단계별 사진을 한 줄로 저장한다. 탐구 일지·발표 자료로 쓰기 좋다."""
    fig, axes = plt.subplots(1, len(steps), figsize=(2.2 * len(steps), 2.8))
    axes = np.atleast_1d(axes)
    for ax, (name, img) in zip(axes, steps.items()):
        ax.imshow(img, cmap="gray")
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_wrong(wrong, path):
    """틀린 사진들을 '정답→예측'과 함께 모아 저장한다 (오답 모음)."""
    n = len(wrong)
    cols = min(n, 8)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(1.6 * cols, 1.9 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (x, true, pred) in zip(axes.flat, wrong):
        ax.imshow(x.reshape(28, 28), cmap="gray")
        ax.set_title(f"정답 {true} → {pred}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
def label_from_name(path):
    """'7_s03_1.jpg' → 7. 이름이 숫자로 시작하지 않으면 None."""
    first = path.stem.split("_")[0]
    return int(first) if first.isdigit() and len(first) == 1 else None


def main():
    parser = argparse.ArgumentParser(description="손글씨 숫자 사진 인식")
    parser.add_argument("target", help="사진 파일 하나 또는 사진이 든 폴더")
    parser.add_argument("--model", choices=["mlp", "knn"], default="mlp")
    parser.add_argument("--raw", action="store_true", help="전처리 없이 크기만 줄여서 예측 (실험 A)")
    parser.add_argument("--threshold", type=int, default=90, help="잡티 제거 기준 밝기 (0~255)")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)
    model = joblib.load(MODEL_DIR / f"{args.model}.joblib")

    target = Path(args.target)
    if target.is_dir():
        paths = sorted(p for p in target.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    else:
        paths = [target]
    if not paths:
        raise SystemExit("사진을 찾지 못함")

    mode = "raw" if args.raw else "prep"
    correct, labeled, wrong = 0, 0, []
    per_digit_total, per_digit_correct = [0] * 10, [0] * 10
    for path in paths:
        if args.raw:
            x, steps = raw_resize(path)
        else:
            x, steps = preprocess(path, args.threshold)

        # predict_proba: 숫자 0~9 각각일 확률. 가장 높은 것이 예측값이다.
        # (최근접 이웃은 '이웃 k개 중 몇 개가 그 숫자였나'의 비율이다.)
        proba = model.predict_proba(x.reshape(1, -1))[0]
        top3 = np.argsort(proba)[::-1][:3]
        pred = int(top3[0])

        true = label_from_name(path)
        mark = ""
        if true is not None:
            labeled += 1
            per_digit_total[true] += 1
            if pred == true:
                correct += 1
                per_digit_correct[true] += 1
                mark = "  O"
            else:
                mark = f"  X (정답 {true})"
                wrong.append((x, true, pred))
        ranking = ", ".join(f"{d}:{proba[d]:.2f}" for d in top3)
        print(f"{path.name:30s} → 예측 {pred}   [{ranking}]{mark}")

        # 사진이 하나일 때는 전처리 단계 그림을 저장해서 눈으로 확인한다
        if len(paths) == 1:
            out = OUTPUT_DIR / f"steps_{path.stem}_{mode}.png"
            save_steps(steps, f"{path.name}  →  예측 {pred}", out)
            print(f"단계별 그림 저장: {out}")

    if labeled:
        print(f"\n[{args.model} / {'전처리 없음' if args.raw else '전처리'}] 정확도: {correct}/{labeled} = {correct / labeled * 100:.1f}%")
        # 숫자별 정확도: 어느 숫자가 약한지 보기
        print("숫자별 정확도:")
        for d in range(10):
            total = per_digit_total[d]
            if total:
                print(f"  {d}: {per_digit_correct[d]}/{total} = {per_digit_correct[d] / total * 100:.0f}%")
    if wrong:
        out = OUTPUT_DIR / f"wrong_{args.model}_{mode}.png"
        save_wrong(wrong, out)
        print(f"오답 모음 저장: {out}")


if __name__ == "__main__":
    main()
