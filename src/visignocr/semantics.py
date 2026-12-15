from __future__ import annotations

import re
import unicodedata

MAIN_VI = {
    "No_entry": "Cấm đi ngược chiều", "No_cars": "Cấm ô tô", "No_cars_turn_right": "Cấm ô tô rẽ phải",
    "No_cars_turn_left": "Cấm ô tô rẽ trái", "No_motorcycles": "Cấm mô tô", "No_trucks": "Cấm xe tải",
    "No_trucks_over_2.5T": "Cấm xe tải trên 2,5 tấn", "No_pedestrians": "Cấm người đi bộ", "Height_limit": "Hạn chế chiều cao",
    "No_turn_left": "Cấm rẽ trái", "No_turn_right": "Cấm rẽ phải", "No_U_turn": "Cấm quay đầu",
    "No_turn_left_and_U_turn": "Cấm rẽ trái và quay đầu", "Speed_limit_40": "Tốc độ tối đa 40 km/h",
    "Speed_limit_50": "Tốc độ tối đa 50 km/h", "Speed_limit_60": "Tốc độ tối đa 60 km/h", "Speed_limit_70": "Tốc độ tối đa 70 km/h",
    "Speed_limit_80": "Tốc độ tối đa 80 km/h", "Speed_limit_90": "Tốc độ tối đa 90 km/h", "Speed_limit_100": "Tốc độ tối đa 100 km/h",
    "Speed_limit_120": "Tốc độ tối đa 120 km/h", "No_honking": "Cấm bấm còi", "No_stopping_and_parking": "Cấm dừng và đỗ xe",
    "No_parking": "Cấm đỗ xe", "No_parking_odd_days": "Cấm đỗ xe ngày lẻ", "No_parking_even_days": "Cấm đỗ xe ngày chẵn",
    "No_straight_ahead": "Cấm đi thẳng", "No_turn_left_and_right": "Cấm rẽ trái và rẽ phải", "Dangerous_curve_left": "Chỗ ngoặt nguy hiểm bên trái",
    "Dangerous_curve_right": "Chỗ ngoặt nguy hiểm bên phải", "Road_narrows": "Đường bị thu hẹp", "Road_narrows_left": "Đường bị thu hẹp bên trái",
    "Road_narrows_right": "Đường bị thu hẹp bên phải", "Crossroad": "Giao nhau với đường cùng cấp",
    "Intersection_with_non_priority_road": "Giao nhau với đường không ưu tiên", "Give_way": "Giao nhau với đường ưu tiên",
    "Road_bump": "Gồ giảm tốc", "Pedestrian_crossing": "Đường người đi bộ cắt ngang", "Children_crossing": "Trẻ em",
    "Road_works": "Công trường", "Overhead_power_lines": "Đường dây điện phía trên", "Clearance_height": "Chiều cao tĩnh không",
    "Slow_down": "Đi chậm", "Go_straight": "Hướng đi thẳng", "Keep_right": "Hướng phải đi vòng sang phải", "Roundabout": "Nơi giao nhau chạy theo vòng xuyến",
    "Main_road": "Đường ưu tiên", "End_main_road": "Hết đoạn đường ưu tiên", "Pedestrian_crossing_zone": "Đường người đi bộ sang ngang",
    "Hospital": "Bệnh viện", "Bus_stop": "Điểm dừng xe buýt", "Market": "Chợ", "Other_prohibition_signs": "Biển cấm",
    "No_slow_moving_vehicles": "Cấm xe thô sơ", "U_turn_area": "Nơi quay đầu xe", "Pedestrian_overpass": "Cầu vượt cho người đi bộ",
    "Width_limit": "Hạn chế chiều ngang", "Weight_limit": "Hạn chế tải trọng", "No_trailers": "Cấm xe kéo rơ moóc",
    "No_vehicles_carrying_dangerous_goods": "Cấm xe chở hàng nguy hiểm", "Tunnel": "Đường hầm", "No_bicycles": "Cấm xe đạp",
    "Cliff_ahead": "Vực sâu phía trước", "Min_speed_limit_30": "Tốc độ tối thiểu 30 km/h", "Min_speed_limit_60": "Tốc độ tối thiểu 60 km/h",
    "Min_distance_between_vehicles": "Cự ly tối thiểu giữa hai xe", "No_overtaking": "Cấm vượt", "End_min_speed_limit_30": "Hết hạn chế tốc độ tối thiểu",
    "No_motorcycles_and_slow_vehicles": "Cấm mô tô và xe thô sơ", "End_dual_carriageway": "Hết đường đôi",
    "No_buses_and_trucks": "Cấm xe khách và xe tải", "Two_way_traffic": "Đường hai chiều", "Accident_area": "Khu vực hay xảy ra tai nạn",
    "Turn_left_only": "Chỉ được rẽ trái", "Turn_right_only": "Chỉ được rẽ phải", "One_way_road": "Đường một chiều",
    "Railway_crossing_with_gates": "Giao nhau với đường sắt có rào chắn", "Underpass": "Hầm chui", "Residential_area": "Khu đông dân cư",
    "End_residential_area": "Hết khu đông dân cư", "No_cars_U_turn": "Cấm ô tô quay đầu", "Multiple_curves": "Nhiều chỗ ngoặt nguy hiểm",
    "Intersection_with_non_priority_road_right": "Giao nhau với đường không ưu tiên bên phải",
    "Intersection_with_non_priority_road_left": "Giao nhau với đường không ưu tiên bên trái", "T_junction": "Giao nhau hình chữ T",
    "T_junction_right": "Giao nhau hình chữ T bên phải", "T_junction_left": "Giao nhau hình chữ T bên trái", "End_no_overtaking": "Hết cấm vượt",
    "End_all_prohibitions": "Hết tất cả lệnh cấm", "End_tunnel": "Hết đường hầm", "Road_reserved_for_cars": "Đường dành cho ô tô",
    "Expressway": "Đường cao tốc", "Axle_weight_limit": "Hạn chế tải trọng trên trục xe", "Road_closed": "Đường cấm",
    "Dead_end": "Đường cụt", "Reserved_for_disabled": "Dành cho người khuyết tật", "Checkpoint": "Trạm kiểm tra", "Parking_area": "Nơi đỗ xe",
    "Steep_descent_5_percent": "Dốc xuống nguy hiểm", "Steep_ascent_5_percent": "Dốc lên nguy hiểm",
    "Lane_direction_sign": "Hướng đi trên mỗi làn đường", "Vehicle_lane_assignment": "Làn đường dành cho từng loại xe",
    "Speed_limit": "Tốc độ tối đa cho phép", "Min_speed_limit": "Tốc độ tối thiểu cho phép", "Steep_descent": "Dốc xuống nguy hiểm",
    "Steep_ascent": "Dốc lên nguy hiểm", "Pass_either_side": "Được đi thẳng hoặc vòng sang hai bên",
}

VEHICLES = ["XE THÔ SƠ", "XE CƠ GIỚI", "XE TẢI", "XE KHÁCH", "XE BUÝT", "XE CON", "XE MÁY", "XE GẮN MÁY", "XE ĐẠP",
            "XE ĐẠP ĐIỆN", "XE BA GÁC", "XÍCH LÔ", "XE CỨU THƯƠNG", "XE CỨU HỎA", "XE ƯU TIÊN", "XE ĐẦU KÉO", "RƠ MOÓC",
            "XE CHỞ HÀNG", "XE BỒN", "Ô TÔ", "MÔ TÔ", "XE LAM", "XE ĐƯA ĐÓN", "XE HỌC SINH", "TAXI"]
DAYS = ["CHỦ NHẬT", "THỨ HAI", "THỨ BA", "THỨ TƯ", "THỨ NĂM", "THỨ SÁU", "THỨ BẢY", "NGÀY LỄ", "NGÀY CHẴN", "NGÀY LẺ", "CẢ NGÀY"]
EXCEPT_WORDS = ["TRỪ", "NGOẠI LỆ", "EXCEPT", "NGOẠI TRỪ"]
_T = r"(\d{1,2})\s*(?:[:hH.]\s*(\d{2}))?\s*(?:h|H|giờ)?"
TIME_RE = re.compile(_T + r"\s*(?:[-–~]|ĐẾN|đến|TỚI|tới)\s*" + _T)
DIST_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(km|m)\b(?!\s*/)", re.I)
WEIGHT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(t|tấn)\b", re.I)
WHEELS_RE = re.compile(r"(\d+)\s*(?:BÁNH\s*)?(?:VÀ\s*(\d+)\s*)?BÁNH")
TOKEN_TIME_RE = re.compile(r"\b(\d{1,2})\s*(?::\s*(\d{2})|\s*GIỜ\b|H\b)")


def _norm(s: str) -> str:
    return " ".join(unicodedata.normalize("NFC", s).upper().split())


def _hhmm(h, m):
    h = int(h); m = int(m) if m else 0
    return f"{h}:{m:02d}" if 0 <= h <= 24 and 0 <= m < 60 else None


def parse_supplement(lines) -> dict:
    raw = " ".join(l for l in lines if l and l.strip())
    up = _norm(raw)
    out = {"times": [], "vehicles": [], "except_vehicles": [], "days": [], "distance": None, "weight": None, "except": False, "note": ""}
    for m in TIME_RE.finditer(up):
        a, b = _hhmm(m.group(1), m.group(2)), _hhmm(m.group(3), m.group(4))
        if a and b and (m.group(2) or m.group(4)): out["times"].append([a, b])
    rest = TIME_RE.sub(" ", up)
    singles = [(_hhmm(m.group(1), m.group(2)), m.group(0)) for m in TOKEN_TIME_RE.finditer(rest)]
    singles = [(t, g) for t, g in singles if t]
    if len(singles) >= 2 and len(singles) % 2 == 0:
        out["times"] += [[singles[i][0], singles[i + 1][0]] for i in range(0, len(singles), 2)]
        for _, g in singles: rest = rest.replace(g, " ", 1)
        rest = rest.replace("SÁNG TỪ:", " ").replace("CHIỀU TỪ:", " ")
    d = DIST_RE.search(rest)
    if d: out["distance"] = f"{d.group(1)} {d.group(2).lower()}"; rest = rest.replace(d.group(0), " ")
    w = WEIGHT_RE.search(rest)
    if w: out["weight"] = f"{w.group(1)} tấn"; rest = rest.replace(w.group(0), " ")
    exc_pos = min([rest.find(x) for x in EXCEPT_WORDS if x in rest] or [-1]) if any(x in rest for x in EXCEPT_WORDS) else -1
    out["except"] = exc_pos >= 0
    def vehicles_in(seg):
        found, s = [], seg
        for v in sorted(VEHICLES, key=len, reverse=True):
            if v in s: found.append(v); s = s.replace(v, " ")
        primitive = "THÔ SƠ" in seg
        for m in WHEELS_RE.finditer(seg):
            found.append(("XE THÔ SƠ " if primitive else "XE ") + m.group(1) + (f" VÀ {m.group(2)}" if m.group(2) else "") + " BÁNH")
        if primitive and any(f.startswith("XE THÔ SƠ ") for f in found): found = [f for f in found if f != "XE THÔ SƠ"]
        elif primitive and "XE THÔ SƠ" not in found: found.append("XE THÔ SƠ")
        return found
    before, after = (rest[:exc_pos], rest[exc_pos:]) if exc_pos >= 0 else (rest, "")
    out["vehicles"], out["except_vehicles"] = vehicles_in(before), vehicles_in(after)
    out["days"] = [x for x in DAYS if x in rest]
    leftover = rest
    leftover = WHEELS_RE.sub(" ", leftover)
    for x in VEHICLES + DAYS + EXCEPT_WORDS + ["THÔ SƠ", "CẤM"]: leftover = leftover.replace(x, " ")
    out["note"] = " ".join(t for t in leftover.split() if t not in {"VÀ", "CÁC", "LOẠI", "TỪ", "-", "/", ",", "XE", ">", "<", ":", "TRÊN"})
    parsed = out["times"] or out["vehicles"] or out["except_vehicles"] or out["days"] or out["distance"] or out["weight"] or out["except"]
    if not parsed and out["note"]: out["note"] = up
    return out


def sentence(main_cls: str | None, meaning: dict | None) -> str:
    base = MAIN_VI.get(main_cls, main_cls.replace("_", " ") if main_cls else "Biển phụ")
    if not meaning: return base
    s = [base]
    lower = lambda xs: ", ".join(x.lower() for x in xs)
    if meaning["vehicles"]: s.append(f"áp dụng cho {lower(meaning['vehicles'])}")
    if meaning["except_vehicles"]: s.append(f"trừ {lower(meaning['except_vehicles'])}")
    elif meaning["except"]: s.append("(có ngoại lệ)")
    if meaning["weight"]: s.append(f"trên {meaning['weight']}")
    if meaning["times"]: s.append("từ " + " và từ ".join(f"{a} đến {b}" for a, b in meaning["times"]))
    if meaning["days"]: s.append("vào " + ", ".join(x.lower() for x in meaning["days"]))
    if meaning["distance"]: s.insert(0, f"Cách {meaning['distance']}:"); s[1] = s[1][0].lower() + s[1][1:]
    if meaning["note"]: s.append(f"— \"{meaning['note']}\"")
    return " ".join(s)


def associate(mains, supps, min_overlap: float = 0.3, max_gap: float = 1.5):
    out = []
    for sx0, sy0, sx1, sy1 in supps:
        best, bi = None, None
        for i, (mx0, my0, mx1, my1) in enumerate(mains):
            ov = max(0.0, min(sx1, mx1) - max(sx0, mx0)) / max(1e-6, min(sx1 - sx0, mx1 - mx0))
            mh = max(my1 - my0, 1e-6); gap = (sy0 - my1) / mh
            if ov >= min_overlap and -0.5 <= gap <= max_gap and my0 < sy0:
                cost = abs(gap) + (1 - ov)
                if best is None or cost < best: best, bi = cost, i
        out.append(bi)
    return out


def associate_chain(mains, supps, **kw):
    out = associate(mains, supps, **kw)
    for _ in range(len(supps)):
        todo = [i for i, a in enumerate(out) if a is None]
        if not todo: break
        done = [j for j, a in enumerate(out) if a is not None]
        if not done: break
        via = associate([supps[j] for j in done], [supps[i] for i in todo], **kw)
        changed = False
        for i, v in zip(todo, via):
            if v is not None: out[i] = out[done[v]]; changed = True
        if not changed: break
    return out
