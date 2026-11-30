"""FVG H1/Daily dan fitur per event (draf, untuk pemeriksaan). SIBI = FVG bearish (pol -1), BISI = FVG bullish (pol +1)."""
import numpy as np, pandas as pd
MIN, LB_H1, LB_D = 0.2, 120, 20

def muat(D):
    b = pd.read_csv(f"{D}/bars_devcalib.csv"); s = pd.read_csv(f"{D}/sessions_devcalib.csv").reset_index(drop=True)
    e = pd.read_csv(f"{D}/events_dev.csv")
    assert (b.bar_idx.values == np.arange(len(b))).all()
    return b, s, e

class Pasar:
    def __init__(self, b, s):
        self.b, self.s = b, s
        self.H, self.L, self.O, self.C, self.A = (b[c].values for c in ("high","low","open","close","atr14_h1"))
        G = b.hours_since_prev.values
        fv = []
        for j in range(2, len(b)):
            if np.nanmax(G[j-1:j+1]) > 2: continue
            if self.L[j] > self.H[j-2] and self.L[j]-self.H[j-2] >= MIN*self.A[j]: fv.append((j, +1, self.H[j-2], self.L[j]))
            if self.H[j] < self.L[j-2] and self.L[j-2]-self.H[j] >= MIN*self.A[j]: fv.append((j, -1, self.H[j], self.L[j-2]))
        self.fv = pd.DataFrame(fv, columns=["j","pol","lo","hi"])
        fd = []
        for i in range(2, len(s)):
            a = s.atr14_d[i]
            if not a > 0: continue
            if s.s_low[i] > s.s_high[i-2] and s.s_low[i]-s.s_high[i-2] >= MIN*a: fd.append((i, +1, s.s_high[i-2], s.s_low[i]))
            if s.s_high[i] < s.s_low[i-2] and s.s_low[i-2]-s.s_high[i] >= MIN*a: fd.append((i, -1, s.s_high[i], s.s_low[i-2]))
        self.fd = pd.DataFrame(fd, columns=["i","pol","lo","hi"])
        self.fd["j"] = [int(s.last_bar_idx[i]) for i in self.fd.i]      # bar H1 terakhir candle ke-3
        self.sd = {d: i for i, d in enumerate(s.session_date)}
    def masuk(self, z, k0, k1):      # fresh hilang: menembus bibir dekat
        if k1 < k0: return False
        return (self.L[k0:k1+1] < z.hi).any() if z.pol == 1 else (self.H[k0:k1+1] > z.lo).any()
    def tertutup(self, z, k0, k1):   # menembus bibir jauh
        if k1 < k0: return False
        return (self.L[k0:k1+1] < z.lo).any() if z.pol == 1 else (self.H[k0:k1+1] > z.hi).any()
    def zona_h1(self, t): return self.fv[(self.fv.j < t) & (self.fv.j >= t-LB_H1)]
    def zona_d(self, si): return self.fd[(self.fd.i < si) & (self.fd.i >= si-LB_D)]

def level_dalam(P, zonas, lvl, d, t):
    """F5/F6: 0 tidak; 1 menahan (PDH: SIBI, PDL: BISI); 2 searah. Zona terbaru yang memenuhi."""
    ok = [z for z in zonas.itertuples() if z.lo < lvl < z.hi and not P.tertutup(z, z.j+1, t-1)]
    if not ok: return 0, None
    z = max(ok, key=lambda z: z.j)
    return (1 if z.pol == -d else 2), z

def sentuh_fvg(P, zonas, lvl, d, t):
    """#3: FVG fresh di luar level yang disentuh candle sentuhan -> (kedalaman, posisi close, zona)."""
    best = None
    for z in zonas.itertuples():
        if d == 1 and not (z.pol == -1 and z.lo >= lvl): continue
        if d == -1 and not (z.pol == 1 and z.hi <= lvl): continue
        if P.masuk(z, z.j+1, t-1): continue
        if not (P.H[t] > z.lo if d == 1 else P.L[t] < z.hi): continue
        h = z.hi - z.lo
        dep = (P.H[t]-z.lo)/h if d == 1 else (z.hi-P.L[t])/h
        pos = (P.C[t]-z.lo)/h if d == 1 else (z.hi-P.C[t])/h
        if best is None or dep > best[0]: best = (dep, pos, z)
    return best
