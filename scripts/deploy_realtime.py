import argparse, collections, ctypes, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from visignocr import semantics as S

BACKEND = os.environ.get('VISIGN_BACKEND', 'trt')
EDGE_DIR = os.environ.get('VISIGN_EDGE_DIR', os.getcwd())
E = os.path.join(EDGE_DIR, 'engines')
MD = os.path.join(EDGE_DIR, 'models')
FD = str(ROOT / 'data' / 'external' / 'fonts') + os.sep
trt = ort = cud = LOG = None
NP, NAMES, PLATE = {}, {}, set()


def init_backend():
    global trt, ort, cud, LOG, NP, NAMES, PLATE
    if BACKEND == 'trt':
        import tensorrt as trt
        cud = ctypes.CDLL('libcudart.so')
        cud.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        cud.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        LOG = trt.Logger(trt.Logger.WARNING)
        NP = {trt.float32: np.float32, trt.float16: np.float16, trt.int32: np.int32, trt.int8: np.int8, trt.bool: np.bool_}
    else:
        import onnxruntime as ort
    NAMES = {int(k): v for k, v in json.load(open(os.path.join(MD, 'det91_names.json'), encoding='utf-8')).items()}
    PLATE = {k for k, v in NAMES.items() if v.startswith('supp')}


def dmalloc(n):
    p = ctypes.c_void_p(); r = cud.cudaMalloc(ctypes.byref(p), max(int(n), 16)); assert r == 0, r; return p.value
def h2d(dst, a): a = np.ascontiguousarray(a); assert cud.cudaMemcpy(dst, a.ctypes.data, a.nbytes, 1) == 0
def d2h(a, src): assert cud.cudaMemcpy(a.ctypes.data, src, a.nbytes, 2) == 0


def ort_session(name):
    so = ort.SessionOptions(); so.intra_op_num_threads = int(os.environ.get('VISIGN_THREADS', str(max(1, (os.cpu_count() or 2) // 2))))
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(os.path.join(MD, name), so, providers=['CPUExecutionProvider'])


class Engine:
    def __init__(self, path):
        with open(path, 'rb') as f: self.e = trt.Runtime(LOG).deserialize_cuda_engine(f.read())
        self.c = self.e.create_execution_context(); self.n = self.e.num_bindings
        self.name = [self.e.get_binding_name(i) for i in range(self.n)]; self.idx = {k: i for i, k in enumerate(self.name)}
        self.inp = [self.e.binding_is_input(i) for i in range(self.n)]; self.dt = [NP[self.e.get_binding_dtype(i)] for i in range(self.n)]
        self.ptr = [0] * self.n; self.own = [0] * self.n
        for i in range(self.n):
            shp = self.e.get_binding_shape(i)
            if -1 in tuple(shp): shp = self.e.get_profile_shape(0, i)[2] if self.inp[i] else None
            if shp is None:
                continue
            self.own[i] = dmalloc(int(np.prod(shp)) * np.dtype(self.dt[i]).itemsize); self.ptr[i] = self.own[i]
    def alloc_out(self, name, nbytes): i = self.idx[name]; self.own[i] = dmalloc(nbytes); self.ptr[i] = self.own[i]
    def shape(self, name, shp): assert self.c.set_binding_shape(self.idx[name], tuple(shp))
    def out_shape(self, name): return tuple(self.c.get_binding_shape(self.idx[name]))
    def put(self, name, a): i = self.idx[name]; h2d(self.ptr[i], a.astype(self.dt[i], copy=False))
    def get(self, name):
        i = self.idx[name]; a = np.empty(self.out_shape(name), self.dt[i]); d2h(a, self.ptr[i]); return a
    def run(self): assert self.c.execute_v2(self.ptr)


DH_, DW_ = 736, 1280


def nms_xyxy(b, s, th):
    if len(b) == 0: return []
    k = cv2.dnn.NMSBoxes([[float(x0), float(y0), float(x1 - x0), float(y1 - y0)] for x0, y0, x1, y1 in b], [float(v) for v in s], 0.0, th)
    return sorted(np.array(k).reshape(-1).tolist())


class Detector:
    def __init__(self, conf=0.3):
        self.conf = conf
        if BACKEND == 'trt': self.m = Engine(os.path.join(E, 'det91_fp16.engine'))
        else: self.s = ort_session('det91_yolo11s.onnx')
        self.buf = np.full((DH_, DW_, 3), 114, np.uint8)
    def __call__(self, frame):
        H, W = frame.shape[:2]; assert (H, W) == (720, 1280)
        top = (DH_ - H) // 2; self.buf[top:top + H] = frame
        x = cv2.dnn.blobFromImage(self.buf, 1 / 255.0)
        if BACKEND == 'trt': self.m.put('images', x); self.m.run(); o = self.m.get('output0')[0]
        else: o = self.s.run(None, {'images': x})[0][0]
        sc = o[4:]; cls = sc.argmax(0); conf = sc[cls, np.arange(sc.shape[1])]; keep = conf >= self.conf
        b, cls, conf = o[:4, keep].T, cls[keep], conf[keep]
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2 - top, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2 - top], 1) if len(b) else np.zeros((0, 4))
        off = xyxy + cls[:, None] * 4096.0
        k = nms_xyxy(off, conf, 0.7); xyxy, cls, conf = xyxy[k], cls[k], conf[k]
        dets = []
        for grp in (lambda c: c not in PLATE, lambda c: c in PLATE):
            ii = [i for i in range(len(cls)) if grp(int(cls[i]))]
            for j in nms_xyxy(xyxy[ii], conf[ii], 0.5):
                i = ii[j]; x0, y0, x1, y1 = np.clip(xyxy[i], [0, 0, 0, 0], [W, H, W, H]).tolist()
                dets.append(dict(cls=NAMES[int(cls[i])], box=[x0, y0, x1, y1], score=float(conf[i]), plate=int(cls[i]) in PLATE))
        return dets


def order_quad(pts):
    p = np.asarray(pts, np.float32).reshape(4, 2); s, d = p.sum(1), p[:, 1] - p[:, 0]
    out = np.stack([p[s.argmin()], p[d.argmin()], p[s.argmax()], p[d.argmax()]])
    if len({tuple(x) for x in out.tolist()}) < 4:
        c = p.mean(0); p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]; out = np.roll(p, -int(p.sum(1).argmin()), 0)
    return out


def grow_quad(q, mx=0.05, my=0.15):
    tl, tr, br, bl = q; h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr), 1.0)
    ux = (tr - tl) / max(np.linalg.norm(tr - tl), 1e-6); uy = (bl - tl) / max(np.linalg.norm(bl - tl), 1e-6); dx, dy = ux * h * mx, uy * h * my
    return np.stack([tl - dx - dy, tr + dx - dy, br + dx + dy, bl - dx + dy]).astype(np.float32)


def cut_line(img, quad):
    q = grow_quad(order_quad(quad)); tl, tr, br, bl = q
    w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))); h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    w, h = max(w, 2), max(h, 2)
    m = cv2.getPerspectiveTransform(q, np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32))
    c = cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if c.shape[0] > 1.5 * c.shape[1]: c = np.ascontiguousarray(np.rot90(c, 1))
    return c


class Reader:
    def __init__(self, enc='vsf_enc_fp32.engine'):
        meta = json.load(open(os.path.join(MD, 'vsf_meta.json'), encoding='utf-8')); self.meta = meta
        self.sym, self.sos, self.eos = meta['symbols'], meta['sos'], meta['eos']
        L, Hh, dh, TM = meta['L'], meta['heads'], meta['dh'], meta['TM']; self.TM = TM; self.H, self.WMAX = meta['H'], meta['WMAX']
        self.lb = np.full((384, 384, 3), 114, np.uint8)
        if BACKEND != 'trt':
            self.lines_s, self.enc_s, self.step_s = ort_session('lines_obb.onnx'), ort_session('vsf_enc.onnx'), ort_session('vsf_step.onnx')
            self.kv0 = np.zeros((L, 1, Hh, TM, dh), np.float32); return
        self.lines = Engine(os.path.join(E, 'lines_fp16.engine'))
        self.enc = Engine(os.path.join(E, enc)); self.step = Engine(os.path.join(E, 'vsf_step_fp16.engine'))
        cross = L * Hh * (self.WMAX // 4) * dh * 4
        for n in ('cross_k', 'cross_v'): self.enc.alloc_out(n, cross)
        kv = L * Hh * TM * dh * 4
        self.kv = [[dmalloc(kv), dmalloc(kv)], [dmalloc(kv), dmalloc(kv)]]
        self.zero = np.zeros(L * Hh * TM * dh, np.float32)
        s = self.step; s.ptr[s.idx['cross_k']] = self.enc.ptr[self.enc.idx['cross_k']]; s.ptr[s.idx['cross_v']] = self.enc.ptr[self.enc.idx['cross_v']]
        self.lb = np.full((384, 384, 3), 114, np.uint8)

    def detect_lines(self, crop, conf=0.25):
        h, w = crop.shape[:2]; r = min(384 / h, 384 / w); nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
        px, py = (384 - nw) // 2, (384 - nh) // 2; self.lb[:] = 114
        self.lb[py:py + nh, px:px + nw] = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
        xb = cv2.dnn.blobFromImage(self.lb, 1 / 255.0)
        if BACKEND == 'trt': self.lines.put('images', xb); self.lines.run(); o = self.lines.get('output0')[0]
        else: o = self.lines_s.run(None, {'images': xb})[0][0]
        keep = o[4] >= conf; o = o[:, keep]
        if o.shape[1] == 0: return []
        rb = [((float(cx), float(cy)), (float(bw), float(bh)), float(np.degrees(a))) for cx, cy, bw, bh, a in zip(o[0], o[1], o[2], o[3], o[5])]
        k = np.array(cv2.dnn.NMSBoxesRotated(rb, o[4].tolist(), conf, 0.7)).reshape(-1)
        return [((cv2.boxPoints(rb[i]) - [px, py]) / r) for i in k]

    def read_line(self, im):
        h0, w0 = im.shape[:2]; w = max(8, min(self.WMAX, int(round(w0 * self.H / max(h0, 1) / 4)) * 4))
        x = np.asarray(Image.fromarray(im).resize((w, self.H), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None] / 255.0
        if BACKEND != 'trt':
            kc, vc = self.enc_s.run(None, {'x': x}); pk = pv = self.kv0; tok, ids = self.sos, []
            for t in range(self.TM - 1):
                nxt, pk, pv = self.step_s.run(None, {'tok': np.array([tok], np.int64), 't': np.array([t], np.int64), 'past_k': pk, 'past_v': pv, 'cross_k': kc, 'cross_v': vc})
                n = int(nxt[0])
                if n == self.eos: break
                ids.append(n); tok = n
            return ''.join(self.sym[i] for i in ids if i > 2)
        self.enc.shape('x', x.shape); self.enc.put('x', x); self.enc.run(); T = w // 4
        s = self.step
        for n in ('cross_k', 'cross_v'): s.shape(n, self.enc.out_shape(n))
        cur = 0
        for p in self.kv[cur]: h2d(p, self.zero)
        tok, ids, nxt = self.sos, [], np.zeros(1, np.int32)
        for t in range(self.TM - 1):
            s.put('tok', np.array([tok])); s.put('t', np.array([t]))
            s.ptr[s.idx['past_k']], s.ptr[s.idx['past_v']] = self.kv[cur]; s.ptr[s.idx['new_k']], s.ptr[s.idx['new_v']] = self.kv[1 - cur]
            s.run(); d2h(nxt, s.ptr[s.idx['next']]); n = int(nxt[0]); cur = 1 - cur
            if n == self.eos: break
            ids.append(n); tok = n
        return ''.join(self.sym[i] for i in ids if i > 2)

    def read_plate(self, img, box):
        H, W = img.shape[:2]; x0, y0, x1, y1 = box; px, py = (x1 - x0) * 0.25, (y1 - y0) * 0.25
        cx0, cy0, cx1, cy1 = max(0, int(x0 - px)), max(0, int(y0 - py)), min(W, int(np.ceil(x1 + px))), min(H, int(np.ceil(y1 + py)))
        crop = np.ascontiguousarray(img[cy0:cy1, cx0:cx1])
        if crop.size == 0: return []
        quads = sorted([q + [cx0, cy0] for q in self.detect_lines(crop)], key=lambda q: float(q[:, 1].mean()))
        out = []
        for q in quads:
            t = self.read_line(cut_line(img, q))
            if t.strip(): out.append(dict(quad=q.tolist(), text=t))
        return out


def link(dets):
    mains = [d for d in dets if not d['plate']]; plates = [d for d in dets if d['plate']]
    li = S.associate_chain([m['box'] for m in mains], [p['box'] for p in plates])
    return mains, plates, li


def run_images(lst, out, conf):
    det, rd = Detector(conf), Reader(); paths = [l.strip() for l in open(lst) if l.strip()]
    with open(out, 'w', encoding='utf-8') as f:
        for i, p in enumerate(paths):
            img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            t0 = time.perf_counter(); dets = det(img); t1 = time.perf_counter()
            for d in dets:
                if d['plate']: d['lines'] = rd.read_plate(img, d['box'])
            t2 = time.perf_counter()
            f.write(json.dumps(dict(image=os.path.basename(p), dets=dets, det_ms=1000 * (t1 - t0), read_ms=1000 * (t2 - t1)), ensure_ascii=False) + '\n')
            if i % 200 == 0: print(i, len(paths), round(1000 * (t1 - t0), 1), round(1000 * (t2 - t1), 1), flush=True)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


class Tracker:
    def __init__(self, thr=0.3, max_age=10): self.tr, self.nid, self.thr, self.max_age = [], 0, thr, max_age
    def update(self, dets, fi):
        used = set()
        for t in sorted(self.tr, key=lambda t: -t['hits']):
            best, bj = self.thr, None
            for j, d in enumerate(dets):
                if j in used or d['plate'] != t['plate']: continue
                v = iou(t['box'], d['box'])
                if v > best: best, bj = v, j
            if bj is not None:
                d = dets[bj]; used.add(bj); t.update(box=d['box'], last=fi, hits=t['hits'] + 1); t['votes'][d['cls']] += d['score']; d['tid'] = t['id']
        for j, d in enumerate(dets):
            if j in used: continue
            t = dict(id=self.nid, box=d['box'], plate=d['plate'], first=fi, last=fi, hits=1, votes=collections.Counter({d['cls']: d['score']}), reads=[], read_h=0.0)
            self.nid += 1; self.tr.append(t); d['tid'] = t['id']
        self.tr = [t for t in self.tr if fi - t['last'] <= self.max_age]
        return self.tr


def gst(path):
    codec = 'h265parse' if 'hevc' in os.popen(f'gst-discoverer-1.0 "{path}" 2>/dev/null | grep -i video').read().lower() or True else 'h264parse'
    return (f'filesrc location="{path}" ! qtdemux name=d d.video_0 ! queue ! {codec} ! nvv4l2decoder ! '
            'nvvidconv ! video/x-raw,format=BGRx,width=1280,height=720 ! videoconvert ! video/x-raw,format=BGR ! appsink drop=false sync=false max-buffers=4')


def run_video(path, out, conf, max_frames=None, min_h=16.0, max_reads=3):
    det, rd, trk = Detector(conf), Reader(), Tracker()
    cap = cv2.VideoCapture(gst(path), cv2.CAP_GSTREAMER) if BACKEND == 'trt' else cv2.VideoCapture(path)
    if not cap.isOpened(): print('gstreamer failed, falling back to ffmpeg'); cap = cv2.VideoCapture(path)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 29.97
    f = open(out, 'w', encoding='utf-8'); fi = 0; t_start = time.perf_counter()
    f.write(json.dumps(dict(video=os.path.basename(path), fps_in=fps_in, device=os.environ.get('VISIGN_DEVICE', 'Jetson Xavier NX'), engines='TensorRT 8.5 FP16 (text encoder FP32)' if BACKEND == 'trt' else 'ONNX Runtime CPU FP32')) + '\n')
    while True:
        t0 = time.perf_counter(); ok, bgr = cap.read()
        if not ok or (max_frames and fi >= max_frames): break
        if bgr.shape[:2] != (720, 1280): bgr = cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); t1 = time.perf_counter()
        dets = det(img); t2 = time.perf_counter(); tracks = trk.update(dets, fi)
        reads = []
        for t in tracks:
            if not t['plate'] or t['last'] != fi or t['hits'] < 2: continue
            h = t['box'][3] - t['box'][1]
            if h < min_h or len(t['reads']) >= max_reads or (t['reads'] and h < 1.3 * t['read_h']): continue
            lines = rd.read_plate(img, t['box']); t['reads'].append(([l['text'] for l in lines], h)); t['read_h'] = h
            reads.append(dict(tid=t['id'], lines=lines))
        t3 = time.perf_counter()
        cur = [t for t in tracks if t['last'] == fi]
        mains = [t for t in cur if not t['plate']]; plates = [t for t in cur if t['plate']]
        li = S.associate_chain([m['box'] for m in mains], [p['box'] for p in plates])
        rec = dict(fi=fi, t=fi / fps_in,
                   tracks=[dict(tid=t['id'], box=[round(v, 1) for v in t['box']], cls=t['votes'].most_common(1)[0][0], plate=t['plate']) for t in cur],
                   links=[[plates[k]['id'], mains[i]['id']] for k, i in enumerate(li) if i is not None], reads=reads,
                   ms=dict(decode=1000 * (t1 - t0), det=1000 * (t2 - t1), read=1000 * (t3 - t2), total=1000 * (t3 - t0)))
        f.write(json.dumps(rec, ensure_ascii=False) + '\n'); fi += 1
        if fi % 300 == 0: print(fi, 'frames', round(fi / (time.perf_counter() - t_start), 1), 'fps', flush=True)
    wall = time.perf_counter() - t_start
    f.write(json.dumps(dict(summary=True, frames=fi, wall_s=wall, fps=fi / max(wall, 1e-9))) + '\n'); f.close()
    print('done', fi, 'frames', round(fi / wall, 1), 'fps')


def time_stats(v):
    if not v: return None
    v = sorted(v); m = sum(v) / len(v)
    return dict(n=len(v), mean=round(m, 2), median=round((v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2, 2), p95=round(v[int(0.95 * (len(v) - 1))], 2), per_s=round(1000 / m, 1))


def run_bench(path, out, conf, max_frames, warm=30, min_h=16.0):
    det, rd = Detector(conf), Reader()
    cap = cv2.VideoCapture(gst(path), cv2.CAP_GSTREAMER) if BACKEND == 'trt' else cv2.VideoCapture(path)
    if not cap.isOpened(): cap = cv2.VideoCapture(path)
    T = collections.defaultdict(list); crops = []; fi = 0
    while fi < max_frames:
        ok, bgr = cap.read()
        if not ok: break
        if bgr.shape[:2] != (720, 1280): bgr = cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter(); dets = det(img); t1 = time.perf_counter()
        if fi >= warm: T['det'].append(1000 * (t1 - t0))
        for d in dets:
            if not d['plate'] or d['box'][3] - d['box'][1] < min_h: continue
            H, W = img.shape[:2]; x0, y0, x1, y1 = d['box']; px, py = (x1 - x0) * 0.25, (y1 - y0) * 0.25
            cx0, cy0, cx1, cy1 = max(0, int(x0 - px)), max(0, int(y0 - py)), min(W, int(np.ceil(x1 + px))), min(H, int(np.ceil(y1 + py)))
            if cx1 > cx0 and cy1 > cy0: crops.append(np.ascontiguousarray(img[cy0:cy1, cx0:cx1]).copy())
        fi += 1
    for crop in crops[:20]:
        for q in rd.detect_lines(crop): rd.read_line(cut_line(crop, q))
    for crop in crops:
        a = time.perf_counter(); quads = rd.detect_lines(crop); b = time.perf_counter(); ocr = []
        for q in quads:
            c = time.perf_counter(); txt = rd.read_line(cut_line(crop, q)); e = time.perf_counter()
            ocr.append(1000 * (e - c)); T['nchars'].append(len(txt))
        T['lines'].append(1000 * (b - a)); T['ocr'] += ocr; T['plate'].append(1000 * (b - a) + sum(ocr)); T['nlines'].append(len(quads))
    res = dict(device=os.environ.get('VISIGN_DEVICE', 'Jetson Xavier NX'), backend=BACKEND, frames=fi, warmup=warm,
               sign_detector=time_stats(T['det']), line_detector_per_plate=time_stats(T['lines']), recognizer_per_line=time_stats(T['ocr']),
               plate_read=time_stats(T['plate']), lines_per_plate=round(sum(T['nlines']) / max(1, len(T['nlines'])), 2),
               chars_per_line=round(sum(T['nchars']) / max(1, len(T['nchars'])), 1))
    json.dump(res, open(out, 'w'), indent=1); print(json.dumps(res, indent=1))


def export_onnx(run, out):
    import inspect, math, textwrap, types
    import torch, torch.nn as nn, torch.nn.functional as F
    from visignocr.models import visignformer as VN
    from visignocr.models.visignformer import ViSignFormer
    from visignocr.text.vocab import Vocabulary
    RUN, OUT = Path(run), Path(out); OUT.mkdir(parents=True, exist_ok=True)
    ck = torch.load(RUN / "best.pt", map_location="cpu")
    syms = list(Vocabulary.load(ROOT / "data/supp_lines/vocab.json").symbols)
    M = ViSignFormer(syms, **ck["cfg"]).eval(); M.load_state_dict(ck["model"])
    if getattr(M.tok, "degrade", False):
        C_ = M.tok.zone[0].in_channels
        M.tok._wk = [M.tok.bank[k].view(1, 1, 7, 1).expand(C_, 1, 7, 1).contiguous().clone() for k in range(M.tok.bank.shape[0])]
        src = textwrap.dedent(inspect.getsource(VN.AdaptiveZoneTokenizer.forward))
        old = "K[k].view(1, 1, 7, 1).expand(C, 1, 7, 1).contiguous()"; assert old in src
        ns = dict(vars(VN)); exec(src.replace(old, "self._wk[k]"), ns)
        M.tok.forward = types.MethodType(ns["forward"], M.tok)
    L = len(M.dec.layers); a0 = M.dec.layers[0].self_attn; HN = a0.num_heads; D = a0.embed_dim; DH = D // HN; TM = M.max_text


    class Enc(nn.Module):
        def __init__(s): super().__init__(); s.m = M
        def forward(s, x):
            mem, _, _ = s.m.encode(x, None)
            cr = s.m._cross_cache(mem)
            return torch.stack([k for k, _ in cr]), torch.stack([v for _, v in cr])


    class Step(nn.Module):
        def __init__(s): super().__init__(); s.m = M
        def forward(s, tok, t, pk, pv, ck_, cv_):
            m = s.m; pos = torch.arange(TM, device=tok.device)
            h = m.emb(tok)[:, None] + torch.index_select(m.dpos[0], 0, t)[None]
            here = (pos == t).view(1, 1, TM, 1)
            bias = torch.where(pos <= t, 0.0, -1e4).view(1, 1, 1, TM)
            nk, nv = [], []
            for i, layer in enumerate(m.dec.layers):
                a = layer.self_attn
                q, k, v = (m._split_heads(z, a) for z in F.linear(layer.norm1(h), a.in_proj_weight, a.in_proj_bias).chunk(3, -1))
                K = torch.where(here, k, pk[i]); V = torch.where(here, v, pv[i]); nk.append(K); nv.append(V)
                att = torch.softmax(q @ K.transpose(-1, -2) / math.sqrt(DH) + bias, -1)
                h = h + a.out_proj(m._merge_heads(att @ V))
                c = layer.multihead_attn
                q = m._split_heads(F.linear(layer.norm2(h), c.in_proj_weight[:D], c.in_proj_bias[:D]), c)
                att = torch.softmax(q @ ck_[i].transpose(-1, -2) / math.sqrt(DH), -1)
                h = h + c.out_proj(m._merge_heads(att @ cv_[i]))
                h = h + layer.linear2(layer.activation(layer.linear1(layer.norm3(h))))
            nxt = m.out(m.dec_norm(h))[:, 0].argmax(-1).to(torch.int32)
            return nxt, torch.stack(nk), torch.stack(nv)


    def _mha(a, h):
        B, D = h.shape[0], a.embed_dim; Hh = a.num_heads; dh = D // Hh
        q, k, v = F.linear(h, a.in_proj_weight, a.in_proj_bias).chunk(3, -1)
        q, k, v = (z.reshape(B, -1, Hh, dh).transpose(1, 2) for z in (q, k, v))
        o = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(dh), -1) @ v
        return a.out_proj(o.transpose(1, 2).reshape(B, -1, D))
    def _blk(self, x, z, pad_mask=None):
        assert pad_mask is None
        if self.adaptive: s1, b1, g1, s2, b2, g2 = self.mod(z)[:, None].chunk(6, -1)
        else: s1 = b1 = g1 = s2 = b2 = g2 = 0.0
        h = self.n1(x) * (1 + s1) + b1
        x = x + (1 + g1) * _mha(self.attn, h)
        h = self.n2(x) * (1 + s2) + b2
        return x + (1 + g2) * self.mlp(h)
    for blk in M.enc: blk.forward = types.MethodType(_blk, blk)
    M._split_heads = staticmethod(lambda z, attn: z.reshape(z.shape[0], -1, attn.num_heads, z.shape[2] // attn.num_heads).transpose(1, 2))
    torch.backends.mha.set_fastpath_enabled(False)
    def _clamp(self, min=None, max=None):
        r = self
        if min is not None: r = torch.maximum(r, torch.tensor(min, dtype=r.dtype))
        if max is not None: r = torch.minimum(r, torch.tensor(max, dtype=r.dtype))
        return r
    torch.Tensor.clamp = _clamp; torch.Tensor.clamp_min = lambda self, m: _clamp(self, min=m); torch.Tensor.clamp_max = lambda self, m: _clamp(self, max=m)
    enc, step = Enc().eval(), Step().eval()
    with torch.no_grad():
        x = torch.rand(1, 3, 48, 160)
        torch.onnx.export(enc, (x,), OUT / "vsf_enc.onnx", input_names=["x"], output_names=["cross_k", "cross_v"],
                          dynamic_axes={"x": {3: "W"}, "cross_k": {3: "T"}, "cross_v": {3: "T"}}, opset_version=16, dynamo=False)
        kc, vc = enc(x)
        z = torch.zeros(L, 1, HN, TM, DH)
        torch.onnx.export(step, (torch.tensor([M.vocab.sos]), torch.tensor([0]), z, z, kc, vc), OUT / "vsf_step.onnx",
                          input_names=["tok", "t", "past_k", "past_v", "cross_k", "cross_v"], output_names=["next", "new_k", "new_v"],
                          dynamic_axes={"cross_k": {3: "T"}, "cross_v": {3: "T"}}, opset_version=16, dynamo=False)
        bad = 0
        for W in (8, 64, 132, 300, 512):
            x = torch.rand(1, 3, 48, W); ref = M.greedy(x)[0]
            kc, vc = enc(x); pk = pv = torch.zeros(L, 1, HN, TM, DH); tok = torch.tensor([M.vocab.sos]); ids = []
            for t in range(TM - 1):
                nxt, pk, pv = step(tok, torch.tensor([t]), pk, pv, kc, vc); n = int(nxt)
                if n == M.vocab.eos: break
                ids.append(n); tok = torch.tensor([n])
            got = M.vocab.decode(ids); bad += got != ref
            print(W, repr(ref[:30]), repr(got[:30]))
        print("step-loop mismatches", bad)
    import onnxruntime as ort
    so = ort.SessionOptions(); E_ = ort.InferenceSession(str(OUT / "vsf_enc.onnx"), so, providers=["CPUExecutionProvider"])
    S_ = ort.InferenceSession(str(OUT / "vsf_step.onnx"), so, providers=["CPUExecutionProvider"]); bad = 0
    for W in (8, 48, 160, 324, 512):
        x = torch.rand(1, 3, 48, W); ref = M.greedy(x)[0]
        kc, vc = E_.run(None, {"x": x.numpy()}); pk = pv = np.zeros((L, 1, HN, TM, DH), np.float32); tok, ids = M.vocab.sos, []
        for t in range(TM - 1):
            nxt, pk, pv = S_.run(None, {"tok": np.array([tok]), "t": np.array([t]), "past_k": pk, "past_v": pv, "cross_k": kc, "cross_v": vc})
            n = int(nxt[0])
            if n == M.vocab.eos: break
            ids.append(n); tok = n
        got = M.vocab.decode(ids); bad += got != ref; print("ort", W, kc.shape, repr(ref[:25]), repr(got[:25]))
    print("onnxruntime mismatches", bad)
    json.dump({"symbols": M.vocab.symbols, "sos": M.vocab.sos, "eos": M.vocab.eos, "pad": M.vocab.pad, "L": L, "heads": HN, "dh": DH,
               "TM": TM, "H": 48, "WMAX": 512}, open(OUT / "vsf_meta.json", "w"), ensure_ascii=False)
    print("ok", OUT)


def font(w, s): return ImageFont.truetype(FD + f'BeVietnamPro-{w}.ttf', s)


CONFIRM = 6
OW, OH = 1920, 1080; SC = OW / 1280
RED, AMBER, BLUE = (226, 60, 54), (245, 176, 0), (47, 111, 219)
WARN = ('Dangerous', 'Road_narrows', 'Crossroad', 'Intersection', 'T_junction', 'Road_bump', 'Pedestrian_crossing', 'Children',
        'Road_works', 'Slow_down', 'Steep', 'Multiple_curves', 'Cliff', 'Accident', 'Railway', 'Two_way', 'Overhead', 'Give_way', 'Tunnel', 'Market', 'Hospital_ahead')
def colour(cls):
    if cls.startswith(('No_', 'End_')) or cls.endswith(('_limit', 'prohibitions')) or cls == 'Road_closed': return RED
    if any(cls.startswith(w) for w in WARN) and cls != 'Pedestrian_crossing_zone': return AMBER
    return BLUE


MAIN_EN = {'No_parking': 'No parking', 'No_trucks': 'No trucks', 'No_cars_turn_left': 'No left turn for cars',
           'No_cars_turn_right': 'No right turn for cars', 'Pedestrian_crossing_zone': 'Pedestrian crossing',
           'Road_bump': 'Speed bump', 'No_trucks_over_2.5T': 'No trucks over 2.5 t', 'No_turn_right': 'No right turn',
           'No_turn_left': 'No left turn', 'No_stopping_and_parking': 'No stopping or parking', 'No_U_turn': 'No U-turn',
           'No_cars': 'No cars', 'Height_limit': 'Height limit', 'No_slow_moving_vehicles': 'No slow vehicles'}


def fmt_conditions(m):
    out = []
    if m['distance']: out.append(f"In {m['distance']}")
    if m['times']: out.append('  ·  '.join(f'{a}–{b}' for a, b in m['times']))
    if m['vehicles']: out.append('Applies to: ' + ', '.join(v.lower() for v in m['vehicles']))
    if m['except_vehicles']: out.append('Except: ' + ', '.join(v.lower() for v in m['except_vehicles']))
    elif m['except']: out.append('With exceptions')
    if m['weight']: out.append(f"Over {m['weight']}")
    if m['days']: out.append(', '.join(d.lower() for d in m['days']).capitalize())
    if m['note']: out.append(f"“{m['note'].capitalize()}”")
    return out


def corners(d, b, col, w=3, f=0.28):
    x0, y0, x1, y1 = b; L = max(8, f * min(x1 - x0, y1 - y0))
    for (x, y, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        d.line([(x, y + dy * L), (x, y), (x + dx * L, y)], fill=col, width=w)


def render(clip, log, out, t_from=0.0, t_to=1e9, stills=()):
    rows = [json.loads(l) for l in open(log, encoding='utf-8')]
    head, summ = rows[0], [r for r in rows if r.get('summary')]; frames = [r for r in rows[1:] if 'fi' in r]
    reads = collections.defaultdict(list)
    for r in frames:
        for rd in r['reads']:
            box = next(t['box'] for t in r['tracks'] if t['tid'] == rd['tid']); reads[rd['tid']].append((r['fi'], [l['text'] for l in rd['lines']], box[3] - box[1]))
    cap = cv2.VideoCapture(clip); fps = cap.get(cv2.CAP_PROP_FPS)
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (OW, OH))
    f_title, f_rule, f_cond, f_small, f_mono = font('SemiBold', 19), font('SemiBold', 30), font('Medium', 26), font('Medium', 20), font('Medium', 21)
    f_vi = font('Medium', 22)
    crops, last_seen, card_main = {}, {}, {}; seen = collections.Counter()
    ms_hist = collections.deque(maxlen=30); wall_fps = summ[0]['fps'] if summ else None
    for r in frames:
        ok, bgr = cap.read()
        if not ok: break
        t = r['t']
        ms_hist.append(r['ms']['total'])
        if t < t_from: continue
        if t > t_to: break
        img = cv2.cvtColor(cv2.resize(bgr, (OW, OH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        tr = {x['tid']: x for x in r['tracks']}
        for x in r['tracks']:
            seen[x['tid']] += 1
            if not x['plate']:
                last_seen[x['tid']] = r['fi']; b = [v * SC for v in x['box']]
                if b[3] - b[1] >= 28 or x['tid'] not in crops:
                    if x['tid'] not in crops or (b[3] - b[1]) >= crops[x['tid']][1]:
                        x0, y0, x1, y1 = [int(v) for v in b]; pad = int(0.12 * (x1 - x0))
                        c = img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
                        if c.size: crops[x['tid']] = (Image.fromarray(c), b[3] - b[1], x['cls'])
        for p, m in r['links']:
            card_main.setdefault(m, set()).add(p)
        P = Image.fromarray(img); d = ImageDraw.Draw(P, 'RGBA')
        for p, m in r['links']:
            if p in tr and m in tr:
                bp, bm = [v * SC for v in tr[p]['box']], [v * SC for v in tr[m]['box']]
                d.line([((bm[0] + bm[2]) / 2, bm[3]), ((bp[0] + bp[2]) / 2, bp[1])], fill=(255, 255, 255, 200), width=2)
        for x in r['tracks']:
            b = [v * SC for v in x['box']]
            corners(d, b, (255, 255, 255) if x['plate'] else colour(x['cls']), 3)
        now = r['fi']; act = [m for m, f in last_seen.items() if now - f <= 1.5 * fps and m in crops and seen[m] >= CONFIRM]
        act = sorted(act, key=lambda m: -last_seen[m])[:4]
        PX = OW - 470; d.rectangle([PX, 0, OW, OH], fill=(14, 16, 20, 205))
        d.text((PX + 28, 26), 'SIGNS AHEAD', font=f_title, fill=(200, 205, 214))
        d.text((PX + 28, 50), 'Biển báo phía trước', font=f_small, fill=(170, 176, 186))
        y = 88
        for m in act:
            im, _, cls = crops[m]; cls = max([cls], key=len)
            plates = sorted(card_main.get(m, set()), key=lambda p: reads[p][0][0] if reads[p] else 1e9)
            cond = []
            for p in plates:
                if not reads[p]: continue
                vote = collections.Counter()
                for fi_, lines, h in reads[p]: vote[tuple(lines)] += h
                for ln in vote.most_common(1)[0][0]:
                    cur = ''
                    for w in ln.split():
                        tt = (cur + ' ' + w).strip()
                        if d.textlength(tt, font=f_cond) > OW - 34 - (PX + 150) and cur: cond.append(cur); cur = w
                        else: cur = tt
                    if cur: cond.append(cur)
            rule = cls; rule_vi = S.MAIN_VI.get(cls, '')
            def wrap(txt, f):
                out_, cur = [], ''
                for w in txt.split():
                    tt = (cur + ' ' + w).strip()
                    if d.textlength(tt, font=f) > 300 and cur: out_.append(cur); cur = w
                    else: cur = tt
                return out_ + [cur]
            fr = f_rule
            for sz in range(30, 19, -1):
                fr = font('SemiBold', sz)
                if d.textlength(rule, font=fr) <= OW - 34 - (PX + 150): break
            lines_r = [rule]; lines_v = wrap(rule_vi, f_vi) if rule_vi else []
            ch = max(112, 22 + 40 * len(lines_r) + 30 * len(lines_v) + 34 * len(cond) + 18)
            if y + ch > OH - 90: break
            col = colour(cls)
            d.rounded_rectangle([PX + 18, y, OW - 18, y + ch], radius=14, fill=(32, 35, 42, 235))
            d.rectangle([PX + 18, y + 14, PX + 23, y + ch - 14], fill=col)
            th = 84; tw = int(im.width * th / max(im.height, 1)); tw = min(tw, 96)
            P.paste(im.resize((tw, th), Image.LANCZOS), (PX + 38, y + 14))
            tx = PX + 38 + 96 + 16; ty = y + 14
            for ln in lines_r: d.text((tx, ty), ln, font=fr, fill=(245, 246, 248)); ty += 40
            for ln in lines_v: d.text((tx, ty), ln, font=f_vi, fill=(196, 201, 210)); ty += 30
            for c in cond: d.text((tx, ty + 2), c, font=f_cond, fill=(255, 214, 102)); ty += 34
            y += ch + 14
        avg = float(np.mean(ms_hist)); fpsv = wall_fps or 1000 / avg
        d.rectangle([0, OH - 46, PX, OH], fill=(14, 16, 20, 190))
        d.text((24, OH - 36), f"{head.get('device', 'Jetson Xavier NX')}  ·  {head.get('engines', 'TensorRT FP16')}        {fpsv:4.1f} FPS        {avg:5.1f} ms / frame", font=f_mono, fill=(225, 228, 233))
        mm, ss = divmod(t, 60); d.text((PX - 120, OH - 36), f'{int(mm):02d}:{ss:05.2f}', font=f_mono, fill=(225, 228, 233))
        frame = np.asarray(P.convert('RGB'))
        vw.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        for s in stills:
            if abs(t - s) < 0.5 / fps: Image.fromarray(frame).save(out.replace('.mp4', f'_t{s:06.2f}.png'))
    vw.release(); print('wrote', out)


def build_engines(trtexec):
    os.makedirs(E, exist_ok=True)
    jobs = [('det91_fp16', [f'--onnx={MD}/det91_yolo11s.onnx', '--fp16']),
            ('lines_fp16', [f'--onnx={MD}/lines_obb.onnx', '--fp16']),
            ('vsf_enc_fp32', [f'--onnx={MD}/vsf_enc.onnx', '--minShapes=x:1x3x48x8', '--optShapes=x:1x3x48x160', '--maxShapes=x:1x3x48x512']),
            ('vsf_step_fp16', [f'--onnx={MD}/vsf_step.onnx', '--fp16', '--minShapes=cross_k:4x1x8x2x48,cross_v:4x1x8x2x48',
                               '--optShapes=cross_k:4x1x8x40x48,cross_v:4x1x8x40x48', '--maxShapes=cross_k:4x1x8x128x48,cross_v:4x1x8x128x48'])]
    for name, args in jobs:
        eng = os.path.join(E, name + '.engine')
        if os.path.exists(eng): continue
        with open(os.path.join(E, name + '.log'), 'w') as f:
            rc = subprocess.run([trtexec, f'--saveEngine={eng}', *args], stdout=f, stderr=subprocess.STDOUT).returncode
        print(name, 'ok' if rc == 0 else f'FAILED rc={rc}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('export'); p.add_argument('run'); p.add_argument('--out', default=MD)
    p = sub.add_parser('build'); p.add_argument('--trtexec', default='/usr/src/tensorrt/bin/trtexec')
    p = sub.add_parser('images'); p.add_argument('list'); p.add_argument('out'); p.add_argument('--conf', type=float, default=0.3)
    p = sub.add_parser('video'); p.add_argument('clip'); p.add_argument('out'); p.add_argument('--conf', type=float, default=0.3)
    p.add_argument('--max-frames', type=int)
    p = sub.add_parser('bench'); p.add_argument('clip'); p.add_argument('out'); p.add_argument('--conf', type=float, default=0.3)
    p.add_argument('--max-frames', type=int)
    p = sub.add_parser('render'); p.add_argument('clip'); p.add_argument('log'); p.add_argument('out')
    p.add_argument('--from', dest='t_from', type=float, default=0.0); p.add_argument('--to', dest='t_to', type=float, default=1e9)
    p.add_argument('--stills', type=lambda s: [float(x) for x in s.split(',')], default=[])
    a = ap.parse_args()
    if a.cmd == 'export': export_onnx(a.run, a.out)
    elif a.cmd == 'build': build_engines(a.trtexec)
    elif a.cmd == 'render': render(a.clip, a.log, a.out, a.t_from, a.t_to, a.stills)
    else:
        init_backend()
        if a.cmd == 'images': run_images(a.list, a.out, a.conf)
        elif a.cmd == 'video': run_video(a.clip, a.out, a.conf, a.max_frames)
        else: run_bench(a.clip, a.out, a.conf, a.max_frames or 10 ** 9)


if __name__ == '__main__':
    main()
