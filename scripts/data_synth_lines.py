from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
import unicodedata
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from visignocr.text.normalization import normalize_text
from visignocr.text.vocab import Vocabulary

SIGN_WORDS = """
XE|Ô TÔ|XE Ô TÔ|MÔ TÔ|XE MÁY|XE GẮN MÁY|XE TẢI|XE KHÁCH|XE BUÝT|XE CON|XE ĐẠP|XE THÔ SƠ|XE CƠ GIỚI|XE ĐẦU KÉO|
RƠ MOÓC|SƠ MI RƠ MOÓC|XE CỨU THƯƠNG|XE CỨU HỎA|XE CHỞ HÀNG|XÍCH LÔ|XE BA GÁC|XE BỒN|XE CẨU|XE LU|
XE MÁY CHUYÊN DÙNG|XE ƯU TIÊN|PHƯƠNG TIỆN|XE TẢI NHẸ|XE TẢI NẶNG|TÀU HỎA|XE ĐIỆN|XE KÉO|XE SÚC VẬT KÉO|
CẤM|TRỪ|NGOẠI LỆ|ĐƯỢC PHÉP|KHÔNG|DỪNG|ĐỖ|DỪNG XE|ĐỖ XE|QUAY ĐẦU|RẼ TRÁI|RẼ PHẢI|ĐI THẲNG|VƯỢT|BẤM CÒI|
TỐC ĐỘ|TỐI ĐA|TỐI THIỂU|GIỚI HẠN|TẢI TRỌNG|TRỌNG TẢI|CHIỀU CAO|CHIỀU RỘNG|CHIỀU DÀI|KHỐI LƯỢNG|TOÀN BỘ|
TRỤC XE|LÀN|LÀN ĐƯỜNG|LÀN XE|DÀNH CHO|CHỈ DÀNH CHO|ƯU TIÊN|NHƯỜNG ĐƯỜNG|GIẢM TỐC ĐỘ|ĐI CHẬM|NGUY HIỂM|
CẨN THẬN|CHÚ Ý|QUAN SÁT|AN TOÀN|PHÍA TRƯỚC|PHÍA SAU|BÊN TRÁI|BÊN PHẢI|HƯỚNG|HƯỚNG ĐI|LỐI RA|LỐI VÀO|
ĐƯỜNG MỘT CHIỀU|HAI CHIỀU|GIAO NHAU|NGÃ BA|NGÃ TƯ|VÒNG XUYẾN|CẦU|HẦM|ĐƯỜNG HẦM|ĐƯỜNG SẮT|ĐƯỜNG CAO TỐC|
QUỐC LỘ|TỈNH LỘ|TRẠM THU PHÍ|BẾN XE|BÃI ĐỖ XE|NƠI ĐỖ XE|TRẠM DỪNG NGHỈ|KHU DÂN CƯ|KHU VỰC|
KHU CÔNG NGHIỆP|CÔNG TRƯỜNG|ĐANG THI CÔNG|SỬA CHỮA|TRƯỜNG HỌC|BỆNH VIỆN|CHỢ|NGƯỜI ĐI BỘ|SANG ĐƯỜNG|
SANG NGANG|TRẺ EM|GIỜ|TỪ|ĐẾN|SÁNG|TRƯA|CHIỀU|TỐI|ĐÊM|NGÀY|CHỦ NHẬT|THỨ HAI|THỨ BA|THỨ TƯ|THỨ NĂM|
THỨ SÁU|THỨ BẢY|NGÀY LỄ|CẢ NGÀY|TRONG GIỜ|NGOÀI GIỜ|GIỜ CAO ĐIỂM|CÓ|CHỞ|CHỞ HÀNG|HÀNG NGUY HIỂM|
VẬT LIỆU NỔ|CHẤT DỄ CHÁY|TRÊN|DƯỚI|LOẠI|CÁC LOẠI|BÁNH|CHỖ|CHỖ NGỒI|GHẾ|TẤN|KHÁCH|ĐOẠN ĐƯỜNG|KẾT THÚC|
BẮT ĐẦU|HẾT|HẾT CẤM|CÁCH|MÉT|VỈA HÈ|LỀ ĐƯỜNG|DỐC|DỐC CAO|ĐÈO|KHÚC CUA|ĐƯỜNG TRƠN|SƯƠNG MÙ|MƯA|ĐÈN|
CÒI|PHÀ|BẾN PHÀ|CỔNG|CẢNH SÁT|KIỂM TRA|TRẠM|DỪNG LẠI|CHẠY CHẬM|NGƯỢC CHIỀU|ĐI NGƯỢC CHIỀU|MỌI|TẤT CẢ|
VÀ|HOẶC|VỚI|CỦA|THEO|TẠI|ĐI|VỀ|RA|VÀO|LÊN|XUỐNG|QUA|LƯU THÔNG|LƯU Ý|THAM GIA|GIAO THÔNG|HỌC SINH|
GIƯỜNG NẰM|NHÀ GA|SÂN BAY|CẢNG|KHO|BÃI|BẾN|TRUNG TÂM|THÀNH PHỐ|THỊ XÃ|THỊ TRẤN|HUYỆN|XÃ|PHƯỜNG|QUẬN|
TỈNH|ĐƯỜNG|PHỐ|NGÕ|HẺM|KIỆT|ĐẠI LỘ|CẦU VƯỢT|HẦM CHUI|NÚT GIAO|ĐƯỜNG GOM|ĐƯỜNG NHÁNH|CHẠY THẲNG|
GIỮ KHOẢNG CÁCH|KHOẢNG CÁCH|TỐI THIỂU|ĐƯỜNG HẸP|ĐƯỜNG XẤU|ĐÁ LỞ|ĐÁ RƠI|GIÓ NGANG|THÚ RỪNG|GIA SÚC|
VẬT NUÔI|ĐÀO TẠO|SÁT HẠCH|LÁI XE|TÀI XẾ|MỞ|ĐÓNG|CHẠY|THU PHÍ|MIỄN PHÍ|VÉ|TRẢ TIỀN|CỨU HỘ|KHẨN CẤP|
"""
PLACE_SYLLABLES = """LÊ LỢI|TRẦN HƯNG ĐẠO|NGUYỄN HUỆ|HAI BÀ TRƯNG|ĐIỆN BIÊN PHỦ|LÝ THƯỜNG KIỆT|PHAN ĐÌNH PHÙNG|
VÕ VĂN KIỆT|LÊ DUẨN|NGUYỄN TRÃI|HÀ NỘI|HẢI PHÒNG|ĐÀ NẴNG|HUẾ|CẦN THƠ|BIÊN HÒA|VŨNG TÀU|NHA TRANG|ĐÀ LẠT|
QUY NHƠN|VINH|THANH HÓA|NAM ĐỊNH|BẮC NINH|HẠ LONG|LẠNG SƠN|LÀO CAI|SA PA|BUÔN MA THUỘT|PLEIKU|CÀ MAU|
RẠCH GIÁ|LONG AN|BẾN TRE|MỸ THO|SÓC TRĂNG|TÂY NINH|BÌNH DƯƠNG|THỦ ĐỨC|TÂN BÌNH|GÒ VẤP|BÌNH THẠNH|PHÚ NHUẬN|
CỦ CHI|NHÀ BÈ|HÓC MÔN|QUANG TRUNG|LÊ THÁNH TÔN|PHẠM VĂN ĐỒNG|NGUYỄN VĂN LINH|TRƯỜNG CHINH|CỘNG HÒA|
HOÀNG VĂN THỤ|CÁCH MẠNG THÁNG TÁM|NAM KỲ KHỞI NGHĨA|XUÂN THỦY|KIM MÃ|GIẢI PHÓNG|ĐỐNG ĐA|CẦU GIẤY|
LONG BIÊN|HOÀN KIẾM|HAI CHÂU|NINH KIỀU|ĐỒNG NAI|KHÁNH HÒA|QUẢNG NAM|QUẢNG NGÃI|NGHỆ AN|HÀ TĨNH|
THÁI NGUYÊN|PHÚ THỌ|VĨNH PHÚC|HƯNG YÊN|THÁI BÌNH|NINH BÌNH|BÌNH ĐỊNH|PHÚ YÊN|ĐẮK LẮK|LÂM ĐỒNG|AN GIANG|
KIÊN GIANG|TIỀN GIANG|BẠC LIÊU|TRÀ VINH|VĨNH LONG|ĐỒNG THÁP|HẬU GIANG|BÌNH PHƯỚC|BÀ RỊA|"""
EN_WORDS = """NO|ENTRY|PARKING|STOP|SLOW|DANGER|WORKS|AHEAD|ROAD|TRUCK|BUS|CAR|MOTORCYCLE|BICYCLE|PEDESTRIAN|
SCHOOL|HOSPITAL|EXIT|TOLL|BRIDGE|TUNNEL|KEEP|LEFT|RIGHT|ONLY|TIME|LANE|DISTANCE|EXCEPT|AREA|ZONE|END|
CAUTION|CROSSING|SPEED|LIMIT|HEIGHT|WIDTH|WEIGHT|MAX|MIN|TURN|U-TURN|ONE WAY|DETOUR|CLOSED|OPEN|"""

ONSETS = ["", "b", "c", "ch", "d", "đ", "g", "gh", "gi", "h", "k", "kh", "l", "m", "n", "ng", "ngh", "nh",
          "p", "ph", "qu", "r", "s", "t", "th", "tr", "v", "x"]
RHYMES = """a ai ao au ay an ang anh am ap at ac ach ăn ăng ăm ăp ăt ăc âu ây ân âng âm âp ât âc e eo en eng em
ep et ec ê êu ên ênh êm êp êt êch i ia iu in inh im ip it ich iêu iên iêng iêm iêp iêt iêc o oi on ong om
op ot oc oa oai oay oan oang oanh oat oac oach oe oen oet oăn oăng oăt oăc ô ôi ôn ông ôm ôp ôt ôc ơ ơi ơn
ơm ơp ơt u ua ui un ung um up ut uc uân uâng uât uây uê uênh uy uya uyên uyêt uyt uynh uych uôi uôn uông
uôm uôt uôc ư ưa ưi ưu ưng ưn ưt ưc ươi ươu ươn ương ươm ươp ươt ươc y yên yêu""".split()
TONES = ["", "̀", "́", "̉", "̃", "̣"]
VOWELS = set("aăâeêioôơuưy")
MARKED = set("ăâêôơ")


def _split(block: str) -> list[str]:
    return [w.strip() for w in block.replace("\n", "").split("|") if w.strip()]


def make_syllable(rng: random.Random) -> str:
    onset, rhyme = rng.choice(ONSETS), rng.choice(RHYMES)
    if rhyme.startswith("y") and onset:
        onset = ""
    if (onset == "qu" and rhyme[0] in "uư") or (onset == "gi" and rhyme[0] == "i"):
        onset = rng.choice(["h", "t", "l"])
    stop = rhyme.endswith(("p", "t", "c", "ch"))
    tone = rng.choice(["́", "̣"]) if stop else rng.choice(TONES)
    idx = [i for i, ch in enumerate(rhyme) if ch in VOWELS]
    if tone and idx:
        marked = [i for i in idx if rhyme[i] in MARKED]
        if marked:
            pos = marked[-1]
        elif idx[-1] < len(rhyme) - 1:
            pos = idx[-1]
        elif len(idx) == 3:
            pos = idx[1]
        elif len(idx) == 2 and rhyme[:2] in ("oa", "oe", "uy"):
            pos = idx[rng.random() < 0.5]
        else:
            pos = idx[0]
        rhyme = rhyme[:pos + 1] + tone + rhyme[pos + 1:]
    return unicodedata.normalize("NFC", onset + rhyme)


def make_numeric(rng: random.Random) -> str:
    def hhmm(lo=0, hi=23):
        h = rng.randint(lo, hi); m = rng.choice([0, 0, 0, 30, 30, 15, 45])
        hs = f"{h:02d}" if rng.random() < 0.15 else str(h)
        return f"{hs}:{m:02d}"
    kind = rng.choices(["range", "time", "dist", "weight", "height", "speed", "prefixed", "count"],
                       [30, 5, 15, 10, 10, 8, 14, 8])[0]
    if kind == "range":
        return f"{hhmm(4, 12)}{rng.choice(['-', '-', '-', '–'])}{hhmm(12, 23)}" if rng.random() < .8 else f"{hhmm(17, 23)}-{hhmm(0, 7)}"
    if kind == "time":
        return hhmm()
    if kind == "dist":
        v = rng.choice([rng.randint(1, 20) * 10, rng.randint(1, 9) * 100, rng.randint(1, 5) * 50])
        return rng.choice([f"{v} m", f"{v}m", f"{rng.randint(1, 30)} km", f"{rng.randint(1, 9)},{rng.randint(1, 9)} km"])
    if kind == "weight":
        return rng.choice([f"{rng.randint(1, 40)}T", f"{rng.randint(1, 40)} T", f"{rng.randint(1, 9)},{rng.randint(1, 9)}T",
                           f"{rng.randint(1, 40)} TẤN", f"{rng.randint(1, 9)},{rng.randint(1, 9)} t"])
    if kind == "height":
        return f"{rng.randint(1, 5)},{rng.randint(0, 9)} m"
    if kind == "speed":
        return rng.choice([f"{rng.randint(2, 12) * 10} km/h", f"{rng.randint(2, 12) * 10}km/h"])
    if kind == "count":
        return rng.choice([f"{rng.randint(2, 50)} CHỖ", f"{rng.randint(2, 6)} BÁNH", f"> {rng.randint(1, 40)}T",
                           f"≥ {rng.randint(2, 50)} CHỖ", f"≤ {rng.randint(1, 9)},{rng.randint(0, 9)} m", f"({rng.randint(1, 99)})"])
    pre = rng.choice(["TỪ", "SÁNG", "CHIỀU", "TỐI", "GIỜ", "SÁNG TỪ", "CHIỀU TỪ", "CÁCH", "TRÊN", "DƯỚI"])
    sep = rng.choice([" ", ": ", ":", " "])
    return f"{pre}{sep}{hhmm(4, 22)}{'-' + hhmm(12, 23) if rng.random() < .6 else ''}"


class TextSource:
    def __init__(self, rng: random.Random, train_words: list[str]):
        self.rng = rng
        self.sign, self.place, self.en = _split(SIGN_WORDS), _split(PLACE_SYLLABLES), _split(EN_WORDS)
        self.train_words = train_words

    def sample(self) -> tuple[str, str]:
        r = self.rng
        gen = r.choices(["lexicon", "syllable", "numeric", "place", "english", "train", "mixed"],
                        [30, 22, 18, 8, 5, 7 if self.train_words else 0, 10])[0]
        if gen == "lexicon":
            text = " ".join(r.choice(self.sign) for _ in range(r.choice([1, 1, 2, 2, 3])))
        elif gen == "syllable":
            text = " ".join(make_syllable(r) for _ in range(r.randint(1, 5)))
        elif gen == "numeric":
            text = make_numeric(r)
        elif gen == "place":
            text = r.choice(["", "", "ĐƯỜNG ", "QUẬN ", "PHƯỜNG ", "HƯỚNG ĐI ", "ĐI "]) + r.choice(self.place)
            text = text if r.random() < .8 else f"QUẬN {r.randint(1, 12)}"
        elif gen == "english":
            text = " ".join(r.choice(self.en) for _ in range(r.choice([1, 1, 2])))
        elif gen == "train":
            text = " ".join(r.choice(self.train_words) for _ in range(r.randint(1, 4)))
        else:
            text = r.choice(self.sign)
        case = r.random()
        if gen == "numeric":
            pass
        elif gen == "english" and case < .4:
            text = text.capitalize()
        elif case < .08:
            text = text.lower()
        elif case < .14:
            text = " ".join(w[:1].upper() + w[1:].lower() for w in text.split(" "))
        elif gen != "syllable" or case < .9:
            text = text.upper()
        if gen == "mixed":
            parts = [text, make_numeric(r)]; r.shuffle(parts); text = " ".join(parts)
        p = r.random()
        if p < .03:
            text = f"({text})"
        elif p < .05:
            text += r.choice([".", "!", "?", ";", ":"])
        elif p < .06:
            text = f'"{text}"' if r.random() < .5 else f"'{text}'"
        elif p < .075:
            text += f" {r.randint(1, 100)}%" if r.random() < .5 else f" +{r.randint(1, 9)}"
        elif p < .085:
            text = text.replace(" ", r.choice(["/", "-", ", ", ". "]), 1)
        return normalize_text(" ".join(text.split())), gen


PALETTES = [
    ((200, 30, 35), (245, 245, 245)), ((150, 20, 25), (235, 230, 225)), ((20, 70, 170), (245, 245, 245)),
    ((10, 50, 130), (230, 235, 240)), ((245, 245, 245), (20, 20, 20)), ((230, 225, 215), (30, 30, 30)),
    ((250, 200, 20), (20, 20, 20)), ((0, 110, 70), (245, 245, 245)), ((245, 245, 245), (200, 30, 35)),
    ((245, 245, 245), (20, 70, 170)), ((25, 25, 25), (240, 200, 40)), ((40, 40, 40), (240, 240, 240)),
]
PALETTE_W = [16, 8, 12, 6, 14, 6, 6, 5, 5, 4, 2, 3]


class Renderer:
    def __init__(self, font_dir: Path, rng: random.Random):
        self.rng = rng
        self.fonts = []
        for path in sorted(font_dir.glob("*.ttf")):
            cmap = set(TTFont(str(path), lazy=True).getBestCmap())
            self.fonts.append((path, cmap))
        if not self.fonts:
            raise SystemExit(f"No .ttf fonts in {font_dir}; see data/external/fonts/SOURCES.md")

    def _font(self, path: Path, size: int):
        font = ImageFont.truetype(str(path), size)
        try:
            axes = font.get_variation_axes()
            values = [self.rng.uniform(max(a["minimum"], 500), min(a["maximum"], 750)) if a.get("name") in (b"Weight", "Weight")
                      else a["default"] for a in axes]
            font.set_variation_by_axes(values)
        except (OSError, AttributeError, KeyError):
            pass
        return font

    def render(self, text: str) -> tuple[Image.Image, dict] | None:
        r = self.rng
        usable = [(p, c) for p, c in self.fonts if all(ord(ch) in c for ch in text if ch != " ")]
        if not usable:
            return None
        path, _ = r.choice(usable)
        size = r.randint(44, 72)
        font = self._font(path, size)
        bg, fg = r.choices(PALETTES, PALETTE_W)[0]
        jitter = lambda c: tuple(int(np.clip(v + r.randint(-25, 25), 0, 255)) for v in c)
        bg, fg = jitter(bg), jitter(fg)
        stroke = r.choice([0, 0, 0, 1])
        probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        x0, y0, x1, y1 = probe.textbbox((0, 0), text, font=font, stroke_width=stroke)
        ascent, descent = font.getmetrics()
        th = ascent + descent
        top, bottom = int(th * r.uniform(0.05, 0.3)), int(th * r.uniform(0.05, 0.3))
        side_l, side_r = int(th * r.uniform(0.05, 0.4)), int(th * r.uniform(0.05, 0.4))
        w, h = (x1 - x0) + side_l + side_r, th + top + bottom
        img = Image.new("RGB", (w, h), bg)
        draw = ImageDraw.Draw(img)
        if r.random() < 0.4:
            grad = np.linspace(r.uniform(0.8, 1.1), r.uniform(0.8, 1.1), h)[:, None, None]
            img = Image.fromarray(np.clip(np.asarray(img, np.float32) * grad, 0, 255).astype(np.uint8)); draw = ImageDraw.Draw(img)
        if r.random() < 0.15:
            y = r.choice([max(1, top // 3), h - 1 - max(1, bottom // 3)])
            draw.line([(0, y), (w, y)], fill=fg, width=max(1, th // 20))
        draw.text((side_l - x0, top), text, font=font, fill=fg, stroke_width=stroke, stroke_fill=fg)
        squeeze = r.uniform(0.75, 1.1)
        target_h = r.choice([r.randint(16, 30), r.randint(20, 48), r.randint(30, 64)])
        target_w = max(1, round(w * squeeze * target_h / h))
        img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        if r.random() < 0.2:
            img = img.filter(ImageFilter.GaussianBlur(r.uniform(0.3, 0.9)))
        return img, {"font": path.name, "font_size": size, "bg": bg, "fg": fg, "stroke": stroke,
                     "squeeze": round(squeeze, 3), "height": target_h}


LOW_CONTRAST_P = 0.25
BLEED_P, TIGHT_P, TINY_P = 0.35, 0.30, 0.25


class RendererV2(Renderer):

    def render(self, text: str, neighbours: tuple[str, str] | None = None) -> tuple[Image.Image, dict] | None:
        r = self.rng
        lines = [text] + ([n for n in neighbours if n] if neighbours else [])
        usable = [(p, c) for p, c in self.fonts if all(ord(ch) in c for t in lines for ch in t if ch != " ")]
        if not usable:
            return None
        path, _ = r.choice(usable)
        size = r.randint(44, 72)
        font = self._font(path, size)
        low_contrast = r.random() < LOW_CONTRAST_P
        if low_contrast:
            g = r.randint(110, 215); d = r.randint(30, 75) * r.choice([-1, -1, 1])
            tint = [r.randint(-12, 12) for _ in range(3)]
            bg = tuple(int(np.clip(g + t, 0, 255)) for t in tint); fg = tuple(int(np.clip(g + d + t, 0, 255)) for t in tint)
        else:
            bg, fg = r.choices(PALETTES, PALETTE_W)[0]
            jitter = lambda c: tuple(int(np.clip(v + r.randint(-25, 25), 0, 255)) for v in c)
            bg, fg = jitter(bg), jitter(fg)
        stroke = r.choice([0, 0, 0, 1])
        probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        x0, _, x1, _ = probe.textbbox((0, 0), text, font=font, stroke_width=stroke)
        ascent, descent = font.getmetrics(); th = ascent + descent
        side_l, side_r = int(th * r.uniform(0.05, 0.4)), int(th * r.uniform(0.05, 0.4))
        w = (x1 - x0) + side_l + side_r
        gap = int(th * r.uniform(-0.05, 0.35))
        pad = 2 * th + 2 * gap + 10
        img = Image.new("RGB", (w, th + 2 * pad), bg); draw = ImageDraw.Draw(img)
        top = pad
        draw.text((side_l - x0, top), text, font=font, fill=fg, stroke_width=stroke, stroke_fill=fg)
        bleed = bool(neighbours) and r.random() < BLEED_P
        if bleed:
            above, below = neighbours
            for t, y in ((above, top - gap - th), (below, top + th + gap)):
                if t and r.random() < 0.8:
                    bx0, _, bx1, _ = probe.textbbox((0, 0), t, font=font, stroke_width=stroke)
                    x = (w - (bx1 - bx0)) // 2 + int(th * r.uniform(-0.5, 0.5)) - bx0
                    draw.text((x, y), t, font=font, fill=fg, stroke_width=stroke, stroke_fill=fg)
        if bleed:
            m_top, m_bot = -(gap + th * r.uniform(0.1, 0.45)), gap + th * r.uniform(0.1, 0.45)
        elif r.random() < TIGHT_P:
            m_top, m_bot = th * r.uniform(-0.06, 0.04), th * r.uniform(-0.06, 0.04)
        else:
            m_top, m_bot = th * r.uniform(0.05, 0.3), th * r.uniform(0.05, 0.3)
        y0c, y1c = int(top - (m_top if m_top < 0 else m_top)), int(top + th + (m_bot if m_bot > 0 else m_bot))
        if bleed: y0c, y1c = int(top + m_top), int(top + th + m_bot)
        img = img.crop((0, max(0, y0c), w, min(img.height, y1c)))
        h = img.height
        if r.random() < 0.4:
            grad = np.linspace(r.uniform(0.8, 1.1), r.uniform(0.8, 1.1), h)[:, None, None]
            img = Image.fromarray(np.clip(np.asarray(img, np.float32) * grad, 0, 255).astype(np.uint8))
        squeeze = r.uniform(0.75, 1.1)
        tiny = r.random() < TINY_P
        target_h = r.randint(9, 18) if tiny else r.choice([r.randint(16, 30), r.randint(20, 48), r.randint(30, 64)])
        target_w = max(1, round(w * squeeze * target_h / h))
        img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        if r.random() < (0.35 if tiny else 0.2):
            img = img.filter(ImageFilter.GaussianBlur(r.uniform(0.3, 0.9)))
        return img, {"font": path.name, "font_size": size, "bg": bg, "fg": fg, "stroke": stroke, "squeeze": round(squeeze, 3),
                     "height": target_h, "low_contrast": low_contrast, "bleed": bleed, "tiny": tiny}


def ctc_ok(text_ids: list[int], width: int, height: int, model_h=48, max_w=320, stride=4) -> bool:
    w48 = max(1, round(width * model_h / height))
    if w48 > max_w:
        return False
    steps = math.ceil(w48 / stride)
    return steps >= len(text_ids) + sum(a == b for a, b in zip(text_ids, text_ids[1:]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True); ap.add_argument("--num", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--fonts", default="data/external/fonts")
    ap.add_argument("--vocab", default="data/supp_lines/vocab.json")
    ap.add_argument("--train-manifest", help="TRAIN manifest only; its words are recombined (never val/test)")
    ap.add_argument("--style", choices=["v1", "v2"], default="v1", help="v2 = failure-mode-targeted rendering (RendererV2)")
    a = ap.parse_args()
    if a.train_manifest and any(s in Path(a.train_manifest).name for s in ("val", "test")):
        raise SystemExit("--train-manifest must be a training manifest")
    rng = random.Random(a.seed)
    vocab = Vocabulary.load(a.vocab)
    train_words = []
    if a.train_manifest:
        for line in Path(a.train_manifest).read_text(encoding="utf-8").splitlines():
            train_words += [w for w in json.loads(line)["transcription_nfc"].split() if not any(c.isdigit() for c in w)]
        train_words = sorted(set(train_words))
    texts = TextSource(rng, train_words)
    renderer = (RendererV2 if a.style == "v2" else Renderer)(Path(a.fonts), rng)
    out = Path(a.out); (out / "crops").mkdir(parents=True, exist_ok=True)
    rows, stats, rejects = [], collections.Counter(), collections.Counter()
    while len(rows) < a.num:
        text, gen = texts.sample()
        try:
            ids = vocab.encode(text)
        except (KeyError, ValueError):
            rejects["oov"] += 1; continue
        result = renderer.render(text, (texts.sample()[0], texts.sample()[0])) if a.style == "v2" else renderer.render(text)
        if result is None:
            rejects["no_font"] += 1; continue
        img, meta = result
        if not ctc_ok(ids, *img.size):
            rejects["too_wide_or_ctc"] += 1; continue
        crop_id = f"synth_{len(rows):06d}"
        img.save(out / "crops" / f"{crop_id}.png")
        rows.append({"crop_id": crop_id, "crop_path": f"crops/{crop_id}.png", "transcription_nfc": text,
                     "role": "synthetic", "capture_group": "synthetic", "split": "train", "source_type": "synthetic",
                     "generator": gen, "render": meta})
        stats[gen] += 1
    (out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    chars = collections.Counter("".join(r["transcription_nfc"] for r in rows))
    missing = [s for s in vocab.symbols[1:] if s not in chars]
    report = {"num": len(rows), "seed": a.seed, "style": a.style, "generators": dict(stats), "rejected": dict(rejects),
              "unique_strings": len({r["transcription_nfc"] for r in rows}), "fonts": sorted({r["render"]["font"] for r in rows}),
              "vocab_symbols_never_rendered": missing, "train_words_used": len(train_words),
              "note": "Synthetic, train only. Text from hand lexicon / random syllables / numeric templates / train words; "
                      "no val or test labels were read."}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "fonts"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
