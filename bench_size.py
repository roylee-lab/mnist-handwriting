"""
bench_size.py — 모델이 커지면 CPU / GPU / NPU 중 누가 빨라질까?

실행:  uv run bench_size.py
       uv run bench_size.py --widths 128 1024 4096 --seconds 3

하는 일
  784 → H → H → 10 구조의 다층 신경망을 H(숨은 층 칸 수)를 키워 가며 만든다.
  가중치는 무작위 숫자다. 속도는 가중치 값과 상관없이 '계산량'에만 달려 있기 때문에,
  큰 모델을 실제로 학습시키지 않아도 속도 비교는 할 수 있다. (정확도는 의미 없음)

  각 크기마다 장치별로 '1초에 사진 몇 장을 처리하나(처리량)'를 잰다.
  마지막 줄의 AUTO(GPU+NPU)는 두 장치에 일을 나눠 맡겨 동시에 돌리는 방식이다.

원리: 처리 시간 ≈ 고정 준비 시간(데이터 보내기·결과 받기) + 계산량 ÷ 장치의 계산 속도
  모델이 작으면 앞부분(준비 시간)이 대부분이라 CPU가 유리하고,
  모델이 커질수록 뒷부분(계산)이 커져서 계산 전용 장치가 유리해진다.
"""

import argparse
import time

import numpy as np
import openvino as ov
import openvino.opset13 as ops
import openvino.properties.hint as hints

BATCH = 100


def build_model(width, rng):
    """784 → width → width → 10, 무작위 가중치"""
    x_in = ops.parameter([BATCH, 784], np.float32, name="image")
    x = x_in
    for n_in, n_out in [(784, width), (width, width), (width, 10)]:
        W = (rng.standard_normal((n_in, n_out)) / np.sqrt(n_in)).astype(np.float32)
        x = ops.matmul(x, ops.constant(W), False, False)
        if n_out != 10:
            x = ops.relu(x)
    return ov.Model([ops.softmax(x, 1)], [x_in], f"mlp_{width}")


def throughput(core, model, device, config, X, seconds):
    """정해진 시간 동안 요청을 여러 개 겹쳐 보내고, 1초당 처리한 사진 수를 잰다."""
    compiled = core.compile_model(model, device, config)
    try:
        n_req = compiled.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS")
    except RuntimeError:
        n_req = 4
    queue = ov.AsyncInferQueue(compiled, n_req)  # 요청 여러 개를 동시에 처리하는 대기열
    for _ in range(n_req):  # 준비 운동
        queue.start_async({0: X})
    queue.wait_all()

    done = 0
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        for _ in range(n_req):
            queue.start_async({0: X})
        queue.wait_all()
        done += n_req
    return done * BATCH / (time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description="모델 크기별 장치 속도 비교")
    parser.add_argument("--widths", type=int, nargs="+", default=[128, 512, 2048, 4096, 8192])
    parser.add_argument("--seconds", type=float, default=2.0, help="조건마다 측정할 시간")
    args = parser.parse_args()

    core = ov.Core()
    devices = [d for d in ("CPU", "GPU", "NPU") if d in core.available_devices]
    combos = []
    for d in devices:
        combos.append((d, d, {hints.performance_mode: hints.PerformanceMode.THROUGHPUT}))
    if "GPU" in devices and "NPU" in devices:
        # AUTO 장치 + CUMULATIVE_THROUGHPUT: 후보 장치 모두에 모델을 올려 요청을 나눠 처리한다
        combos.append(("AUTO(GPU+NPU)", "AUTO:GPU,NPU",
                       {hints.performance_mode: hints.PerformanceMode.CUMULATIVE_THROUGHPUT}))

    rng = np.random.default_rng(0)
    X = rng.random((BATCH, 784), dtype=np.float32)

    header = ["숨은 칸 수", "가중치 수(만 개)"] + [name for name, _, _ in combos]
    print(" | ".join(header) + "   (단위: 사진 장/초)")
    for width in args.widths:
        model = build_model(width, rng)
        n_params = 784 * width + width * width + width * 10
        cells = [str(width), f"{n_params / 1e4:,.0f}"]
        for name, device, config in combos:
            try:
                cells.append(f"{throughput(core, model, device, config, X, args.seconds):,.0f}")
            except Exception as e:  # 장치가 그 크기를 못 돌리면 표시만 하고 넘어간다
                cells.append("실패")
                print(f"  [{name}, {width}] {type(e).__name__}: {str(e)[:120]}")
        print(" | ".join(cells))


if __name__ == "__main__":
    main()
