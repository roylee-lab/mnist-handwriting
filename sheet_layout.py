"""
sheet_layout.py — 손글씨 수집지의 칸 위치를 한곳에 정해 두는 파일

make_sheet.py(수집지 만들기)와 split_sheet.py(스캔본 자르기)가 같은 숫자를 쓰도록
위치를 여기에만 적어 둔다. 위치를 바꾸면 두 프로그램이 함께 바뀐다.
단위는 mm, A4 = 210 × 297 mm.
"""

PAGE_W, PAGE_H = 210, 297
DPI = 200  # 수집지 그림의 해상도 (1인치 = 25.4mm에 200점)

# 네 모서리의 검은 네모(위치 표시). split_sheet.py가 이 네모를 찾아 종이의 기울기·크기를 바로잡는다.
MARKER = 12  # 한 변 길이
MARKER_CENTERS = {  # 각 네모의 중심 좌표
    "TL": (18, 18),
    "TR": (192, 18),
    "BL": (18, 279),
    "BR": (192, 279),
}

# 칸: 0~9를 한 줄로, 5줄 = 한 사람 50개
COLS, ROWS = 10, 5
CELL = 17           # 칸 한 변 길이
GRID_LEFT = 20      # 칸 묶음의 왼쪽 위 모서리
GRID_TOP = 70
TRIM = 0.12         # 자를 때 칸 테두리선이 들어가지 않도록 안쪽으로 12% 깎는다


def mm_to_px(mm):
    return round(mm * DPI / 25.4)


def cell_box_mm(row, col):
    """(row, col) 칸의 (왼, 위, 오른, 아래) 좌표(mm)"""
    left = GRID_LEFT + col * CELL
    top = GRID_TOP + row * CELL
    return left, top, left + CELL, top + CELL
