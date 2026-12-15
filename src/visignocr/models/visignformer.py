from __future__ import annotations

import math

import torch
from torch import nn

from visignocr.text.diacritics import decompose

N_COND = 8


class ARVocab:
    def __init__(self, symbols):
        self.symbols = ["<pad>", "<sos>", "<eos>"] + [s for s in symbols if s not in ("<blank>",)]
        self.c2i = {c: i for i, c in enumerate(self.symbols)}; self.pad, self.sos, self.eos = 0, 1, 2

    def __len__(self): return len(self.symbols)
    def encode(self, text): return [self.sos] + [self.c2i[c] for c in text] + [self.eos]
    def decode(self, ids):
        out = []
        for i in ids:
            if i == self.eos: break
            if i > 2: out.append(self.symbols[i])
        return "".join(out)


def conv_bn(cin, cout, stride):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.GELU())


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__(); self.a = conv_bn(c, c, 1); self.b = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))
    def forward(self, x): return nn.functional.gelu(x + self.b(self.a(x)))


class Stem(nn.Module):
    def __init__(self, c=256):
        super().__init__()
        self.net = nn.Sequential(conv_bn(3, 64, 1), ResBlock(64), conv_bn(64, 128, 2), ResBlock(128), ResBlock(128),
                                 conv_bn(128, c, 2), ResBlock(c), ResBlock(c), ResBlock(c))
    def forward(self, x): return self.net(x)


class ZoneTokenizer(nn.Module):
    def __init__(self, c, d, bounds=(0.3, 0.75), zones=True):
        super().__init__(); self.bounds, self.zones = bounds, zones; n = 3 if zones else 1
        self.zone = nn.ModuleList([nn.Conv2d(c, c, (3, 1), 1, (1, 0)) for _ in range(n)])
        self.proj = nn.Linear(n * c, d)

    def forward(self, f):
        H = f.shape[2]; a, b = max(1, round(H * self.bounds[0])), max(2, round(H * self.bounds[1]))
        parts = [f[:, :, :a], f[:, :, a:b], f[:, :, b:]] if self.zones else [f]
        z = [conv(p).amax(2) for conv, p in zip(self.zone, parts)]
        return self.proj(torch.cat(z, 1).transpose(1, 2))


class AdaptiveZoneTokenizer(nn.Module):
    def __init__(self, c, d, init=(0.3, 0.75), tau=0.04, pool="lse", adaptive=True, hidden=32, H=12, degrade=False, deg_init="zero"):
        super().__init__(); self.tau, self.pool, self.adaptive, self.degrade, self.deg_init = tau, pool, adaptive, degrade, deg_init
        if degrade:
            self.blur_rows = (0.0, 0.5, 1.0, 2.0)
            ks = []
            for sr in self.blur_rows:
                k = torch.zeros(7); k[3] = 1.0
                if sr > 0: k = torch.exp(-0.5 * (torch.arange(7) - 3.0) ** 2 / sr ** 2); k = k / k.sum()
                ks.append(k)
            self.register_buffer("bank", torch.stack(ks))
            sp1 = math.log(math.e - 1)
            a0 = 1.0 if deg_init == "theory" else 0.0
            self.a_raw, self.b_raw = nn.Parameter(torch.tensor(a0)), nn.Parameter(torch.tensor(a0))
            self.mf_gate = nn.Parameter(torch.tensor(a0))
            self.tau_gate = nn.Parameter(torch.tensor(a0))
            self.log_sigma0 = nn.Parameter(torch.tensor(math.log(0.03)))
        self.zone = nn.ModuleList([nn.Conv2d(c, c, (3, 1), 1, (1, 0)) for _ in range(3)])
        self.proj = nn.Linear(3 * c, d)
        self.squeeze = nn.Conv2d(c, hidden, 1)
        self.head = nn.Conv1d(hidden * H, 2, 3, 1, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.log_t = nn.Parameter(torch.zeros(3, c))
        u1 = math.log(init[0] / (1 - init[0])); r = (init[1] - init[0]) / (1 - init[0]); u2 = math.log(r / (1 - r))
        self.register_buffer("u0", torch.tensor([u1, u2]))
        self.last = None

    def boundaries(self, f):
        B, C, H, W = f.shape
        u = self.u0.view(1, 2, 1).expand(B, 2, W)
        if self.adaptive:
            u = u + self.head(self.squeeze(f).flatten(1, 2))
        b1 = torch.sigmoid(u[:, 0]); b2 = b1 + (1 - b1) * torch.sigmoid(u[:, 1])
        return b1, b2

    def forward(self, f, phys=None):
        B, C, H, W = f.shape
        tau, phi = self.tau, None
        if self.degrade and phys is not None:
            log_c, log_sig, s_px = phys[:, 0], phys[:, 1], phys[:, 2]
            s_rows = s_px / 4
            centres = torch.tensor(self.blur_rows, device=f.device, dtype=f.dtype)
            pi = torch.softmax(-(s_rows[:, None] - centres[None, :, None]) ** 2 / (2 * 0.2 ** 2), 1)
            K = self.bank.to(f.dtype); fb = 0
            for k in range(K.shape[0]):
                fk = f if k == 0 else nn.functional.conv2d(f, K[k].view(1, 1, 7, 1).expand(C, 1, 7, 1).contiguous(), padding=(3, 0), groups=C)
                fb = fb + pi[:, k][:, None, None] * fk
            f = f + self.mf_gate * (fb - f)
            sig2 = torch.exp(2 * log_sig); s02 = torch.exp(2 * self.log_sigma0)
            a, b = self.a_raw, self.b_raw
            lim = (-3.0, 4.0) if self.deg_init == "theory" else (-1.5, 1.5)
            phi = torch.exp((a * torch.log1p(sig2.float() / s02) - b * log_c.float()).clamp(*lim))
            tau = self.tau * torch.sqrt((1 + self.tau_gate * s_rows ** 2).clamp(min=0.25))[:, None]
        b1, b2 = self.boundaries(f); self.last = (b1.detach(), b2.detach())
        y = (torch.arange(H, device=f.device, dtype=f.dtype) + 0.5) / H
        y = y.view(1, H, 1); b1, b2 = b1[:, None], b2[:, None]
        sg = torch.sigmoid
        m = [sg((b1 - y) / tau), sg((y - b1) / tau) * sg((b2 - y) / tau), sg((y - b2) / tau)]
        out = []
        for k, (conv, mk) in enumerate(zip(self.zone, m)):
            g = conv(f).float(); mk = mk[:, None].float().clamp_min(1e-6)
            if self.pool == "lse":
                t = self.log_t[k].exp().view(1, C, 1, 1)
                if phi is not None: t = t * phi[:, None, None, :]
                z = t[:, :, 0] * (torch.logsumexp(g / t + mk.log(), 2) - torch.logsumexp(mk.log(), 2))
            else:
                z = (g + (mk.log())).amax(2)
            out.append(z)
        return self.proj(torch.cat(out, 1).transpose(1, 2))


class DegradationEstimator(nn.Module):
    def __init__(self, c, hidden=64):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(c, hidden, 3, 1, 1), nn.GELU())
        self.head = nn.Sequential(nn.Conv1d(2 * hidden, hidden, 3, 1, 1), nn.GELU(), nn.Conv1d(hidden, 3, 5, 1, 2))
        with torch.no_grad(): self.head[-1].bias.copy_(torch.tensor([0.0, -5.0, -3.0]))

    def forward(self, f):
        h = self.conv(f); r = self.head(torch.cat([h.mean(2), h.std(2)], 1))
        return torch.stack([r[:, 0], r[:, 1], nn.functional.softplus(r[:, 2])], 1)


class ColumnAttnTokenizer(nn.Module):
    def __init__(self, c, d):
        super().__init__(); self.conv = nn.Conv2d(c, c, (3, 1), 1, (1, 0)); self.score = nn.Conv2d(c, 1, 1); self.proj = nn.Linear(c, d)

    def forward(self, f):
        g = self.conv(f); a = self.score(g).softmax(2)
        return self.proj((a * g).sum(2).transpose(1, 2))


class CondEstimator(nn.Module):
    def __init__(self, c, zdim):
        super().__init__(); self.z = nn.Sequential(nn.Linear(2 * c, zdim), nn.GELU(), nn.Linear(zdim, zdim)); self.head = nn.Linear(zdim, N_COND)
    def forward(self, f):
        s = torch.cat([f.mean((2, 3)), f.std((2, 3))], 1); z = self.z(s); return z, self.head(z)


class AdaLNBlock(nn.Module):
    def __init__(self, d, heads, zdim, mlp=4, drop=0.1, adaptive=True):
        super().__init__(); self.adaptive = adaptive
        self.n1, self.n2 = nn.LayerNorm(d, elementwise_affine=not adaptive), nn.LayerNorm(d, elementwise_affine=not adaptive)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, mlp * d), nn.GELU(), nn.Dropout(drop), nn.Linear(mlp * d, d))
        self.mod = nn.Linear(zdim, 6 * d); nn.init.zeros_(self.mod.weight); nn.init.zeros_(self.mod.bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x, z, pad_mask=None):
        if self.adaptive: s1, b1, g1, s2, b2, g2 = self.mod(z)[:, None].chunk(6, -1)
        else: s1 = b1 = g1 = s2 = b2 = g2 = 0.0
        h = self.n1(x) * (1 + s1) + b1
        x = x + (1 + g1) * self.drop(self.attn(h, h, h, key_padding_mask=pad_mask, need_weights=False)[0])
        h = self.n2(x) * (1 + s2) + b2
        return x + (1 + g2) * self.drop(self.mlp(h))


class DiacriticAux(nn.Module):
    def __init__(self, d, symbols):
        super().__init__()
        dec = [decompose(s) for s in symbols]
        bases = sorted({b for b, _, _ in dec}); marks = sorted({m for _, m, _ in dec}); tones = sorted({t for _, _, t in dec})
        self.register_buffer("bi", torch.tensor([bases.index(b) for b, _, _ in dec]))
        self.register_buffer("mi", torch.tensor([marks.index(m) for _, m, _ in dec]))
        self.register_buffer("ti", torch.tensor([tones.index(t) for _, _, t in dec]))
        self.base, self.mark, self.tone = nn.Linear(d, len(bases)), nn.Linear(d, len(marks)), nn.Linear(d, len(tones))

    def loss(self, h, tgt, pad=0):
        v = tgt != pad; hv, t = h[v], tgt[v]; ce = nn.functional.cross_entropy
        return ce(self.base(hv), self.bi[t]) + ce(self.mark(hv), self.mi[t]) + ce(self.tone(hv), self.ti[t])

    def loss_split(self, h, tgt_base, tgt_dia, pad=0):
        ce = nn.functional.cross_entropy; vb, vd = tgt_base != pad, tgt_dia != pad
        lb = ce(self.base(h[vb]), self.bi[tgt_base[vb]]) if vb.any() else h.sum() * 0
        if not vd.any(): return lb
        hd, td = h[vd], tgt_dia[vd]
        return lb + ce(self.mark(hd), self.mi[td]) + ce(self.tone(hd), self.ti[td])


class ViSignFormer(nn.Module):
    def __init__(self, symbols, d=384, enc_layers=8, dec_layers=4, heads=8, zdim=128, c=256, max_len=256, max_text=72,
                 zones=True, adaptive=True, zone_mode="fixed", zone_pool="lse", degrade=False, deg_init="theory"):
        super().__init__(); self.cfg = {"zones": zones, "adaptive": adaptive, "zone_mode": zone_mode, "zone_pool": zone_pool, "degrade": degrade, "deg_init": deg_init}
        assert not degrade or (zones and zone_mode in ("soft", "adaptive") and zone_pool == "lse"), "degrade needs the LSE zone tokenizer"
        self.deg = DegradationEstimator(c) if degrade else None
        self.vocab = ARVocab(symbols); V = len(self.vocab)
        self.stem, self.cond = Stem(c), CondEstimator(c, zdim)
        if zone_mode == "colattn": self.tok = ColumnAttnTokenizer(c, d)
        elif zones and zone_mode in ("soft", "adaptive"): self.tok = AdaptiveZoneTokenizer(c, d, pool=zone_pool, adaptive=zone_mode == "adaptive", degrade=degrade, deg_init=deg_init)
        else: self.tok = ZoneTokenizer(c, d, zones=zones)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d)); nn.init.trunc_normal_(self.pos, std=0.02)
        self.enc = nn.ModuleList([AdaLNBlock(d, heads, zdim, adaptive=adaptive) for _ in range(enc_layers)]); self.enc_norm = nn.LayerNorm(d)
        self.ctc = nn.Linear(d, V)
        self.emb = nn.Embedding(V, d); self.dpos = nn.Parameter(torch.zeros(1, max_text, d)); nn.init.trunc_normal_(self.dpos, std=0.02)
        layer = nn.TransformerDecoderLayer(d, heads, 4 * d, 0.1, activation="gelu", batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, dec_layers); self.dec_norm = nn.LayerNorm(d); self.out = nn.Linear(d, V)
        self.aux = DiacriticAux(d, self.vocab.symbols); self.max_text = max_text

    def encode(self, x, widths=None, return_phys=False):
        f = self.stem(x); z, cond_logits = self.cond(f); T = f.shape[3]
        pad = None
        if widths is not None:
            lens = torch.clamp((widths + 3) // 4, max=T); pad = torch.arange(T, device=x.device)[None] >= lens[:, None]
        phys_col = self.deg(f) if self.deg is not None else None
        t = self.tok(f, phys_col) if phys_col is not None else self.tok(f)
        t = t + self.pos[:, :T]
        for blk in self.enc: t = blk(t, z, pad)
        phys = None
        if phys_col is not None:
            v = (~pad).float()[:, None] if pad is not None else torch.ones_like(phys_col[:, :1])
            phys = (phys_col * v).sum(2) / v.sum(2).clamp(min=1)
        if return_phys: return self.enc_norm(t), pad, cond_logits, phys
        return self.enc_norm(t), pad, cond_logits

    def decoder_parameters(self):
        return [p for m in (self.emb, self.dec, self.dec_norm, self.out, self.aux) for p in m.parameters()] + [self.dpos]

    def decode_states(self, mem, mem_pad, tgt_in):
        L = tgt_in.shape[1]; causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=tgt_in.device), 1)
        h = self.emb(tgt_in) + self.dpos[:, :L]
        return self.dec_norm(self.dec(h, mem, tgt_mask=causal, tgt_key_padding_mask=tgt_in == self.vocab.pad, memory_key_padding_mask=mem_pad))

    def forward(self, x, tgt_in, widths=None):
        mem, pad, cond_logits, phys = self.encode(x, widths, return_phys=True)
        h = self.decode_states(mem, pad, tgt_in)
        return {"logits": self.out(h), "states": h, "ctc": self.ctc(mem), "mem_pad": pad, "cond": cond_logits, "phys": phys}

    @staticmethod
    def _split_heads(z, attn):
        B, L, d = z.shape; return z.view(B, L, attn.num_heads, d // attn.num_heads).transpose(1, 2)

    @staticmethod
    def _merge_heads(z):
        B, H, L, dh = z.shape; return z.transpose(1, 2).reshape(B, L, H * dh)

    def _cross_cache(self, mem):
        out = []
        for layer in self.dec.layers:
            a = layer.multihead_attn; d = a.embed_dim; w, b = a.in_proj_weight, a.in_proj_bias
            out.append((self._split_heads(nn.functional.linear(mem, w[d:2 * d], b[d:2 * d]), a),
                        self._split_heads(nn.functional.linear(mem, w[2 * d:], b[2 * d:]), a)))
        return out

    def _decode_step(self, tok, t, cross, cache, mem_pad):
        F = nn.functional; h = self.emb(tok)[:, None] + self.dpos[:, t:t + 1]
        keep = None if mem_pad is None else ~mem_pad[:, None, None, :]
        for i, layer in enumerate(self.dec.layers):
            a = layer.self_attn
            q, k, v = (self._split_heads(z, a) for z in F.linear(layer.norm1(h), a.in_proj_weight, a.in_proj_bias).chunk(3, -1))
            if cache[i] is not None: k, v = torch.cat([cache[i][0], k], 2), torch.cat([cache[i][1], v], 2)
            cache[i] = (k, v)
            h = h + a.out_proj(self._merge_heads(F.scaled_dot_product_attention(q, k, v)))
            c = layer.multihead_attn; d = c.embed_dim
            q = self._split_heads(F.linear(layer.norm2(h), c.in_proj_weight[:d], c.in_proj_bias[:d]), c)
            h = h + c.out_proj(self._merge_heads(F.scaled_dot_product_attention(q, cross[i][0], cross[i][1], attn_mask=keep)))
            h = h + layer.linear2(layer.activation(layer.linear1(layer.norm3(h))))
        return self.dec_norm(h)[:, 0]

    def _greedy_cached(self, mem, pad, B, max_len, dev):
        cross, cache = self._cross_cache(mem), [None] * len(self.dec.layers)
        tok = torch.full((B,), self.vocab.sos, dtype=torch.long, device=dev); done = torch.zeros(B, dtype=torch.bool, device=dev)
        ys, probs, states = [tok], [], []
        for t in range(max_len):
            hs = self._decode_step(tok, t, cross, cache, pad); p = self.out(hs).float().softmax(-1); pv, nxt = p.max(-1)
            nxt = torch.where(done, torch.full_like(nxt, self.vocab.pad), nxt)
            ys.append(nxt); probs.append(pv); states.append(hs); done |= nxt == self.vocab.eos; tok = nxt
            if done.all(): break
        return torch.stack(ys, 1), torch.stack(probs, 1), torch.stack(states, 1)

    @torch.no_grad()
    def greedy(self, x, widths=None, max_len=None, kv_cache=True):
        mem, pad, _ = self.encode(x, widths); B = x.shape[0]; max_len = max_len or self.max_text - 1
        if kv_cache:
            ys = self._greedy_cached(mem, pad, B, max_len, x.device)[0]
            return [self.vocab.decode(r[1:].tolist()) for r in ys]
        ys = torch.full((B, 1), self.vocab.sos, dtype=torch.long, device=x.device); done = torch.zeros(B, dtype=torch.bool, device=x.device)
        for _ in range(max_len):
            nxt = self.out(self.decode_states(mem, pad, ys)[:, -1]).argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, self.vocab.pad), nxt); ys = torch.cat([ys, nxt[:, None]], 1)
            done |= nxt == self.vocab.eos
            if done.all(): break
        return [self.vocab.decode(r[1:].tolist()) for r in ys]

    @torch.no_grad()
    def greedy_ids(self, x, widths=None, max_len=None):
        mem, pad, _ = self.encode(x, widths); B = x.shape[0]; max_len = max_len or self.max_text - 1
        ys = torch.full((B, 1), self.vocab.sos, dtype=torch.long, device=x.device); done = torch.zeros(B, dtype=torch.bool, device=x.device)
        for _ in range(max_len):
            nxt = self.out(self.decode_states(mem, pad, ys)[:, -1]).argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, self.vocab.pad), nxt); ys = torch.cat([ys, nxt[:, None]], 1)
            done |= nxt == self.vocab.eos
            if done.all(): break
        logits = self.out(self.decode_states(mem, pad, ys[:, :-1])).float()
        P = logits.softmax(-1).gather(-1, ys[:, 1:, None])[..., 0].masked_fill(ys[:, 1:] == self.vocab.pad, 0.0)
        return ys, P, logits

    @torch.no_grad()
    def greedy_scores(self, x, widths=None, max_len=None, full=False, kv_cache=True):
        mem, pad, _, phys = self.encode(x, widths, return_phys=True); B = x.shape[0]; max_len = max_len or self.max_text - 1
        if kv_cache:
            ys, P, h = self._greedy_cached(mem, pad, B, max_len, x.device); h = h.float()
        else:
            ys = torch.full((B, 1), self.vocab.sos, dtype=torch.long, device=x.device); done = torch.zeros(B, dtype=torch.bool, device=x.device)
            probs = []
            for _ in range(max_len):
                p = self.out(self.decode_states(mem, pad, ys)[:, -1]).float().softmax(-1); pv, nxt = p.max(-1)
                nxt = torch.where(done, torch.full_like(nxt, self.vocab.pad), nxt); ys = torch.cat([ys, nxt[:, None]], 1); probs.append(pv)
                done |= nxt == self.vocab.eos
                if done.all(): break
            h = self.decode_states(mem, pad, ys[:, :-1]).float()
            P = torch.stack(probs, 1)
        dia = torch.minimum(self.aux.mark(h).softmax(-1).amax(-1), self.aux.tone(h).softmax(-1).amax(-1))
        bas = self.aux.base(h).softmax(-1).amax(-1)
        out = []
        for b in range(B):
            ids, cp, dp, bp = ys[b, 1:].tolist(), [], [], []
            for k, i in enumerate(ids):
                if i == self.vocab.eos or i == self.vocab.pad: break
                if i > 2: cp.append(float(P[b, k])); dp.append(float(dia[b, k])); bp.append(float(bas[b, k]))
            if full: out.append((self.vocab.decode(ids), cp, dp, bp, None if phys is None else [float(v) for v in phys[b]]))
            else: out.append((self.vocab.decode(ids), cp, dp))
        return out

    @torch.no_grad()
    def greedy_ctc(self, x, widths=None):
        mem, pad, _ = self.encode(x, widths); ids = self.ctc(mem).argmax(-1); out = []
        for r in ids.tolist():
            s, prev = [], None
            for i in r:
                if i != prev and i > 2: s.append(self.vocab.symbols[i])
                prev = i
            out.append("".join(s))
        return out
