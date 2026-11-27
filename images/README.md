# Hinh anh quan co

Thu muc nay chua hinh anh cac quan co dung trong du an, ve theo mau anh ban gui.

## Tap hinh co trong thu muc (12 anh + 1 preview)

Trang (vang sac, vien trang):
- `white_king.png`  = `wK.png`  — Vua
- `white_queen.png` = `wQ.png`  — Hau
- `white_rook.png`  = `wR.png`  — Xe
- `white_knight.png`= `wN.png`  — Ma
- `white_bishop.png`= `wB.png`  — Tuong
- `white_pawn.png`  = `wp.png`  — Tot

Den (xam sac, vien trang):
- `black_king.png`  = `bK.png`  — Vua
- `black_queen.png` = `bQ.png`  — Hau
- `black_rook.png`  = `bR.png`  — Xe
- `black_knight.png`= `bN.png`  — Ma
- `black_bishop.png`= `bB.png`  — Tuong
- `black_pawn.png`  = `bp.png`  — Tot

Xem truoc tat ca: `preview.png`

## Dinh dang va kich thuoc
- Dinh dang: **PNG** (nen trong suat)
- Kich thuoc: **256×256 px**, deu nhau tat ca quan co

## Ten file ma du an su dung
File `chessMain.py` ham `loadImages()` yeu cau cac ten ngan sau (khong duoc sua ten file):
`wp`, `wR`, `wN`, `wB`, `wK`, `wQ`, `bp`, `bR`, `bN`, `bB`, `bK`, `bQ`
=> duong dan: `images/<ten>.png` (vi du `images/wp.png`)

## Cach su dung
Tai hinh anh vao tu thu muc `images/` trong code, vi du:

```python
import pygame as p
image = p.image.load("images/wp.png").convert_alpha()
image = p.transform.scale(image, (SQUARE_SIZE, SQUARE_SIZE))
```

## Ghi chu
Anh nay la hinh ve thay the (placeholder) tao boi script, gan voi mau anh ban gui.
Neu co anh quan co chuan tu mang, thay the file .png cu (giu nguyen ten file).
