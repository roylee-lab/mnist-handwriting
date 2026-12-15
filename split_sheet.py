"""
split_sheet.py — 스캔한 수집지를 숫자 한 칸씩 잘라 사진 파일로 저장한다

스캔 파일 이름에 학생 번호를 넣어 둔다: s07.jpg, s12.png ...  (이름 대신 번호!)

한 장:         uv run split_sheet.py scans/s07.jpg
폴더 전체:     uv run split_sheet.py scans/
A/B 나누기:    uv run split_sheet.py scans/ --split-ab
               → 학생을 무작위로 반씩 나눠 class_data/A (학습 추가용), class_data/B (시험용)에 저장

저장되는 이름: 7_s07_r3.png = 정답 7, 7번 학생, 3번째 줄
  → predict.py와 실험 C·D가 이름 맨 앞 숫자를 정답으로 읽는다.

원리
  1) 네 모서리의 검은 네모를 찾는다 (속이 꽉 찬 정사각형 덩어리 중 가장 큰 4개).
  2) 네모 4개가 원래 수집지의 제자리에 오도록 사진을 펴고 크기를 맞춘다 (원근 변환).
     → 종이가 조금 기울어 찍히거나 스캔 해상도가 달라도 칸 위치를 정확히 알 수 있다.
  3) sheet_layout.py에 적힌 칸 위치대로 잘라 낸다. 테두리선이 들어가지 않게 안쪽만 자른다.
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from sheet_layout import COLS, MARKER_CENTERS, ROWS, TRIM, CELL, cell_box_mm, mm_to_px

OUTPUT_DIR = Path("outputs")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
ORIGIN = MARKER_CENTERS["TL"]  # 펼친 사진의 (0,0) = 왼쪽 위 네모의 중심


def find_markers(gray):
    """사진에서 모서리 네모 4개의 중심을 찾아 TL, TR, BL, BR 순서로 돌려준다."""
    dark = gray < 100                       # 어두운 점만 남기기
    labels, n = ndimage.label(dark)         # 서로 붙어 있는 어두운 점들을 덩어리로 묶기
    candidates = []
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        h = sl[0].stop - sl[0].start
        w = sl[1].stop - sl[1].start
        area = (labels[sl] == i).sum()
        fill = area / (h * w)               # 네모 안이 얼마나 꽉 찼나 (글씨 획은 낮음)
        if fill > 0.8 and 0.75 < w / h < 1.33 and min(h, w) > 10:
            cy = (sl[0].start + sl[0].stop) / 2
            cx = (sl[1].start + sl[1].stop) / 2
            candidates.append((area, cx, cy))
    if len(candidates) < 4:
        raise ValueError("모서리 네모 4개를 찾지 못함 (네모가 잘리지 않게 종이 전체를 스캔했는지 확인)")
    pts = [(cx, cy) for _, cx, cy in sorted(candidates, reverse=True)[:4]]
    # 왼쪽 위 = x+y가 가장 작음, 오른쪽 아래 = 가장 큼, 오른쪽 위 = x−y가 가장 큼, 왼쪽 아래 = 가장 작음
    tl = min(pts, key=lambda p: p[0] + p[1])
    br = max(pts, key=lambda p: p[0] + p[1])
    tr = max(pts, key=lambda p: p[0] - p[1])
    bl = min(pts, key=lambda p: p[0] - p[1])
    return {"TL": tl, "TR": tr, "BL": bl, "BR": br}


def perspective_coeffs(dst, src):
    """펼친 사진의 점(dst)이 원본 사진의 어느 점(src)에서 왔는지 알려 주는 원근 변환 계수 8개를 구한다."""
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    return np.linalg.solve(np.array(A, float), np.array(b, float))


def flatten_sheet(gray_img):
    """네모 4개를 기준으로 수집지를 반듯하게 편다."""
    found = find_markers(np.array(gray_img))
    keys = ["TL", "TR", "BR", "BL"]
    dst = [(mm_to_px(MARKER_CENTERS[k][0] - ORIGIN[0]), mm_to_px(MARKER_CENTERS[k][1] - ORIGIN[1]))
           for k in keys]
    src = [found[k] for k in keys]
    size = (dst[2][0], dst[2][1])  # 오른쪽 아래 네모 중심까지
    coeffs = perspective_coeffs(dst, src)
    return gray_img.transform(size, Image.Transform.PERSPECTIVE, coeffs,
                              resample=Image.Resampling.BICUBIC, fillcolor=255)


def crop_box_px(row, col):
    left, top, right, bottom = cell_box_mm(row, col)
    t = CELL * TRIM
    return tuple(mm_to_px(v - o) for v, o in
                 [(left + t, ORIGIN[0]), (top + t, ORIGIN[1]),
                  (right - t, ORIGIN[0]), (bottom - t, ORIGIN[1])])


def student_number(path):
    m = re.search(r"s(\d+)", path.stem, re.IGNORECASE) or re.search(r"(\d+)", path.stem)
    if not m:
        raise ValueError(f"{path.name}: 파일 이름에서 학생 번호를 찾지 못함 (예: s07.jpg)")
    return int(m.group(1))


def split_one(path, out_dir):
    """수집지 한 장을 잘라 out_dir에 저장하고, 저장한 칸 수를 돌려준다."""
    student = student_number(path)
    flat = flatten_sheet(Image.open(path).convert("L"))
    out_dir.mkdir(parents=True, exist_ok=True)

    preview = flat.convert("RGB")
    draw = ImageDraw.Draw(preview)
    saved, empty = 0, []
    for row in range(ROWS):
        for col in range(COLS):  # 열 번호 = 그 칸에 쓴 숫자 = 정답
            box = crop_box_px(row, col)
            cell = flat.crop(box)
            ink = (np.array(cell) < 128).sum()   # 어두운 점의 개수
            if ink < 15:                         # 거의 비어 있으면 빈 칸으로 보고 건너뜀
                empty.append(f"{col}(줄{row + 1})")
                draw.rectangle(box, outline=(255, 160, 0), width=3)
                continue
            cell.save(out_dir / f"{col}_s{student:02d}_r{row + 1}.png")
            draw.rectangle(box, outline=(220, 0, 0), width=2)
            saved += 1

    OUTPUT_DIR.mkdir(exist_ok=True)
    preview.thumbnail((900, 1400))
    preview.save(OUTPUT_DIR / f"split_preview_s{student:02d}.png")
    msg = f"{path.name}: 학생 {student}번 → {saved}칸 저장 ({out_dir})"
    if empty:
        msg += f", 빈 칸 {len(empty)}개: {', '.join(empty)}"
    print(msg)
    return student, saved


def main():
    parser = argparse.ArgumentParser(description="수집지 스캔본을 칸별 사진으로 자르기")
    parser.add_argument("target", help="스캔 파일 하나 또는 스캔 파일이 든 폴더")
    parser.add_argument("--out", default="class_data/all", help="저장 폴더 (--split-ab가 아닐 때)")
    parser.add_argument("--split-ab", action="store_true",
                        help="학생을 무작위로 반씩 나눠 class_data/A, class_data/B에 저장")
    args = parser.parse_args()

    target = Path(args.target)
    paths = sorted(p for p in target.iterdir() if p.suffix.lower() in IMAGE_EXTS) \
        if target.is_dir() else [target]

    if not args.split_ab:
        for p in paths:
            split_one(p, Path(args.out))
        print("자른 칸이 맞는지 outputs/split_preview_sXX.png를 열어 확인하기 (빨간 네모 = 저장한 칸)")
        return

    # 사람 단위로 A/B 나누기: 같은 학생의 글씨가 학습과 시험에 함께 들어가지 않게
    rng = np.random.default_rng(42)  # 고정된 난수 → 다시 실행해도 같은 반 나누기
    order = rng.permutation(len(paths))
    half = len(paths) // 2
    rows = []
    for rank, idx in enumerate(order):
        group = "A" if rank < half else "B"
        student, saved = split_one(paths[idx], Path("class_data") / group)
        rows.append({"학생 번호": student, "그룹": group, "저장한 칸 수": saved})
    rows.sort(key=lambda r: r["학생 번호"])
    with open("class_data/groups.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("A/B 나누기 기록: class_data/groups.csv")


if __name__ == "__main__":
    main()
