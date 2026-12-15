"""
run_npu.py — 이미 학습한 다층 신경망(models/mlp.joblib)을 인텔 NPU에서 실행하기

준비:   uv add openvino
비교:   uv run run_npu.py                         (장치별 정확도·속도 비교, MNIST 시험 1만 장)
사진:   uv run run_npu.py --image images/7_test.jpg  (사진 한 장을 NPU로 인식)
장치:   uv run run_npu.py --image images/7_test.jpg --device CPU

원리
  NPU는 '학습'이 아니라 '이미 학습된 모델 실행(추론)'을 위한 장치다.
  NPU는 scikit-learn 모델 파일을 직접 읽지 못한다. 그래서 다층 신경망의 계산을
  OpenVINO(인텔의 인공지능 실행 도구)가 이해하는 계산 그래프로 다시 만든다.

  다층 신경망의 계산은 생각보다 단순하다.
     입력 784개 ─(곱하기 가중치 + 더하기 편향)→ 128칸 ─(음수는 0으로: ReLU)→
     ─(곱하기 가중치 + 더하기 편향)→ 10칸 ─(확률로 바꾸기: Softmax)→ 숫자 0~9의 확률
  학습으로 얻은 것은 이 '가중치'와 '편향' 숫자들뿐이다 (mlp.coefs_, mlp.intercepts_).
  그 숫자들을 그대로 꺼내 같은 계산 순서로 OpenVINO에 옮겨 담는다.
"""

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import openvino as ov
import openvino.opset13 as ops

MODEL_DIR = Path("models")
BATCH = 100  # NPU는 입력 크기가 고정되어야 해서, 사진을 100장씩 묶어 넣는다


def build_ov_model(mlp, batch):
    """scikit-learn 다층 신경망의 가중치로 OpenVINO 계산 그래프를 만든다."""
    activations = {"relu": ops.relu, "tanh": ops.tanh, "logistic": ops.sigmoid}
    if mlp.activation not in activations and mlp.activation != "identity":
        raise ValueError(f"지원하지 않는 활성화 함수: {mlp.activation}")

    # 입력: 사진 batch장 × 784개 밝기값. 크기를 숫자로 못 박는다(정적 크기) → NPU 조건
    image = ops.parameter([batch, 784], np.float32, name="image")
    x = image
    n_layers = len(mlp.coefs_)
    for i, (W, b) in enumerate(zip(mlp.coefs_, mlp.intercepts_)):
        # 한 층의 계산: 입력 × 가중치 + 편향
        x = ops.matmul(x, ops.constant(W.astype(np.float32)), False, False)
        x = ops.add(x, ops.constant(b.astype(np.float32)))
        if i < n_layers - 1 and mlp.activation != "identity":
            x = activations[mlp.activation](x)  # 숨은 층 뒤에만 활성화 함수
    probs = ops.softmax(x, 1)  # 마지막 층: 10개 점수를 합이 1인 확률로
    return ov.Model([probs], [image], "mnist_mlp")


def compile_on(core, mlp, device, batch):
    """그래프를 만들고 장치(CPU/GPU/NPU)에 맞게 컴파일한다. 컴파일 시간도 잰다."""
    model = build_ov_model(mlp, batch)
    t = time.perf_counter()
    compiled = core.compile_model(model, device)
    return compiled, time.perf_counter() - t


def explain_missing_npu(core):
    print(f"\n이 컴퓨터에서 찾은 장치: {core.available_devices}")
    print("NPU가 보이지 않음. 확인할 것:")
    print("  1) 장치 관리자 → '신경 처리 장치(Neural processors)' → 'Intel(R) AI Boost'가 있는지")
    print("  2) 없거나 느낌표가 있으면 인텔 홈페이지에서 'Intel NPU Driver - Windows' 최신판 설치")
    print("  3) 설치 후 재부팅하고 다시 실행")


def benchmark(core, mlp):
    """sklearn(기준)과 OpenVINO 각 장치의 정확도·속도·계산 차이를 비교한다."""
    from train import load_mnist

    _, _, X_test, y_test = load_mnist()
    ref_proba = mlp.predict_proba(X_test)  # 기준: scikit-learn이 계산한 확률

    t = time.perf_counter()
    mlp.predict_proba(X_test)
    sk_time = time.perf_counter() - t
    sk_single = []
    for i in range(200):
        t = time.perf_counter()
        mlp.predict_proba(X_test[i : i + 1])
        sk_single.append(time.perf_counter() - t)

    rows = [("scikit-learn (CPU)", "-", (ref_proba.argmax(1) == y_test).mean() * 100,
             sk_time, np.median(sk_single) * 1000, 0.0)]

    for device in [d for d in ("CPU", "GPU", "NPU") if d in core.available_devices]:
        print(f"[{device}] 컴파일·측정 중...")
        # (1) 100장씩 묶어서 1만 장 전체 처리 → 처리량
        compiled, compile_s = compile_on(core, mlp, device, BATCH)
        compiled(X_test[:BATCH])  # 첫 실행은 준비 시간이 섞이므로 한 번 미리 돌린다
        outs = []
        t = time.perf_counter()
        for s in range(0, len(X_test), BATCH):
            outs.append(compiled(X_test[s : s + BATCH])[0])
        batch_time = time.perf_counter() - t
        proba = np.concatenate(outs)

        # (2) 사진 한 장씩 → 한 장 처리에 걸리는 시간(지연 시간)
        single, _ = compile_on(core, mlp, device, 1)
        single(X_test[:1])
        times = []
        for i in range(200):
            t = time.perf_counter()
            single(X_test[i : i + 1])
            times.append(time.perf_counter() - t)

        acc = (proba.argmax(1) == y_test).mean() * 100
        max_diff = np.abs(proba - ref_proba).max()  # NPU는 정밀도가 낮은 계산(FP16)을 써서 미세한 차이가 생길 수 있다
        rows.append((f"OpenVINO {device}", f"{compile_s:.2f}", acc, batch_time,
                     np.median(times) * 1000, max_diff))

    print("\n실행 방법 | 컴파일(초) | 정확도(%) | 1만 장 처리(초) | 한 장(밀리초) | sklearn과 확률 최대 차이")
    for name, comp, acc, bt, st, diff in rows:
        print(f"{name:20s} | {comp:>8} | {acc:8.2f} | {bt:12.3f} | {st:10.3f} | {diff:.6f}")

    if "NPU" not in core.available_devices:
        explain_missing_npu(core)


def predict_image(core, mlp, path, device, threshold):
    from predict import preprocess

    if device not in core.available_devices:
        explain_missing_npu(core)
        return
    x, _ = preprocess(path, threshold)
    compiled, compile_s = compile_on(core, mlp, device, 1)
    t = time.perf_counter()
    proba = compiled(x.reshape(1, 784))[0][0]
    ms = (time.perf_counter() - t) * 1000
    top3 = np.argsort(proba)[::-1][:3]
    ranking = ", ".join(f"{d}:{proba[d]:.2f}" for d in top3)
    print(f"[{device}] {Path(path).name} → 예측 {top3[0]}   [{ranking}]"
          f"  (컴파일 {compile_s:.2f}초, 추론 {ms:.2f}밀리초)")


def main():
    parser = argparse.ArgumentParser(description="다층 신경망을 NPU에서 실행")
    parser.add_argument("--image", help="인식할 사진 한 장 (없으면 장치별 비교 실행)")
    parser.add_argument("--device", default="NPU", help="CPU / GPU / NPU")
    parser.add_argument("--threshold", type=int, default=90)
    parser.add_argument("--save", action="store_true", help="OpenVINO 모델 파일(models/mlp_ov.xml)로 저장")
    args = parser.parse_args()

    mlp = joblib.load(MODEL_DIR / "mlp.joblib")
    core = ov.Core()
    print(f"사용 가능한 장치: {core.available_devices}")
    if "NPU" in core.available_devices:
        print(f"NPU 이름: {core.get_property('NPU', 'FULL_DEVICE_NAME')}")

    if args.save:
        # .xml(계산 순서) + .bin(가중치 숫자) 두 파일로 저장된다
        ov.save_model(build_ov_model(mlp, 1), MODEL_DIR / "mlp_ov.xml")
        print("저장: models/mlp_ov.xml, models/mlp_ov.bin")

    if args.image:
        predict_image(core, mlp, args.image, args.device, args.threshold)
    else:
        benchmark(core, mlp)


if __name__ == "__main__":
    main()
