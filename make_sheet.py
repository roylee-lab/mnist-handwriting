"""
make_sheet.py — 친구들에게 나눠 줄 손글씨 수집지(A4)를 만든다

실행: uv run make_sheet.py
결과: outputs/sheet.pdf (인쇄용), outputs/sheet.png (미리보기)

인쇄할 때 반드시 '실제 크기(100%)'로 인쇄할 것. '페이지에 맞춤'을 켜면 위치가 어긋날 수 있다.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from sheet_layout import (COLS, MARKER, MARKER_CENTERS, PAGE_H, PAGE_W, ROWS, DPI,
                          cell_box_mm, mm_to_px)

OUTPUT_DIR = Path("outputs")

# 한글 글꼴 후보 (윈도우 / 맥 / 리눅스). 없으면 영어 안내문으로 대신한다.
FONT_CANDIDATES = [
    "C:/Windows/Fonts/malgun.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]


def load_font(size_mm):
    size = mm_to_px(size_mm)
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size), True
    return ImageFont.load_default(size), False


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    img = Image.new("L", (mm_to_px(PAGE_W), mm_to_px(PAGE_H)), 255)  # 흰 종이
    draw = ImageDraw.Draw(img)

    # 1) 모서리 검은 네모 4개
    for cx, cy in MARKER_CENTERS.values():
        half = MARKER / 2
        draw.rectangle([mm_to_px(cx - half), mm_to_px(cy - half),
                        mm_to_px(cx + half), mm_to_px(cy + half)], fill=0)

    # 2) 안내문
    title_font, korean = load_font(7)
    body_font, _ = load_font(4.2)
    if korean:
        title = "손글씨 숫자 수집지"
        lines = ["학생 번호: ________    (이름은 쓰지 마세요)",
                 "각 칸 위에 적힌 숫자를 칸 안에 하나씩, 평소 글씨대로 써 주세요.",
                 "검은 펜으로, 칸 테두리에 닿지 않게 써 주세요."]
    else:
        title = "Handwritten digit sheet"
        lines = ["Student no.: ________   (no names)",
                 "Write the digit shown above each column, in your usual handwriting.",
                 "Use a black pen and stay inside the boxes."]
    draw.text((mm_to_px(30), mm_to_px(30)), title, fill=0, font=title_font)
    for i, line in enumerate(lines):
        draw.text((mm_to_px(30), mm_to_px(42 + i * 6.5)), line, fill=0, font=body_font)

    # 3) 칸: 연한 회색 테두리 (전처리의 잡티 제거 단계에서 지워질 만큼 연하게)
    label_font, _ = load_font(5)
    for col in range(COLS):
        left, top, right, _ = cell_box_mm(0, col)
        draw.text((mm_to_px((left + right) / 2), mm_to_px(top - 4)), str(col),
                  fill=0, font=label_font, anchor="mm")  # 열 위에 쓸 숫자 표시 (칸 밖)
    for row in range(ROWS):
        for col in range(COLS):
            box = [mm_to_px(v) for v in cell_box_mm(row, col)]
            draw.rectangle(box, outline=190, width=2)

    img.save(OUTPUT_DIR / "sheet.png")
    img.save(OUTPUT_DIR / "sheet.pdf", resolution=DPI)  # resolution을 맞춰야 A4 크기로 인쇄된다
    print("저장: outputs/sheet.pdf (인쇄용, 실제 크기 100%로 인쇄), outputs/sheet.png (미리보기)")


if __name__ == "__main__":
    main()
