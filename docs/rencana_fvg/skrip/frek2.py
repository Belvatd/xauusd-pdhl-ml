import sys, numpy as np, pandas as pd
sys.path.insert(0, "."); from fvg_lib import *
b, s, e = muat(sys.argv[1]); P = Pasar(b, s)
print(f"bar {b.ts_ny.iloc[0][:10]}..{b.ts_ny.iloc[-1][:10]}; event dev {len(e)} ({e.session_date.min()}..{e.session_date.max()})")
print(f"FVG H1: {len(P.fv)} (SIBI {(P.fv.pol==-1).sum()}, BISI {(P.fv.pol==1).sum()}); Daily: {len(P.fd)}")
ratio = (e.atr14_d_prev / e.atr14_h1); K = ratio.median(); print(f"K = median ATR_D/ATR_H1 dev = {K:.2f}")
R = []
for ev in e.itertuples():
    d, t, dec, lvl, ent = int(ev.direction_d), int(ev.touch_bar_idx), int(ev.decision_bar_idx), ev.level_price, ev.entry_price
    atr = P.A[dec]; si = P.sd[ev.session_date]; r = dict(id=ev.event_id, d=d, lvl=lvl, t=t, si=si)
    rev, cont = [], []
    for z in P.fv[(P.fv.j <= dec) & (P.fv.j >= dec-LB_H1)].itertuples():
        if P.masuk(z, z.j+1, dec): continue
        x = d*((z.lo-ent) if z.pol == -1 else -(ent-z.hi))/atr
        (cont if x > 0 else rev).append(abs(x))
    r["F1"] = min([x for x in rev if x <= K], default=np.nan)
    r["F2"] = min([x for x in cont if 1 < x <= K], default=np.nan)
    h1 = sentuh_fvg(P, P.zona_h1(t), lvl, d, t); dd = sentuh_fvg(P, P.zona_d(si), lvl, d, t)
    r["F3h1"] = h1[0] if h1 else np.nan; r["F4h1"] = h1[1] if h1 else np.nan
    r["F3h1_bibir_level"] = bool(h1 and abs((h1[2].lo if d == 1 else h1[2].hi) - lvl) < 1e-9)
    r["F3d"] = dd[0] if dd else np.nan
    r["F5"], z5 = level_dalam(P, P.zona_h1(t), lvl, d, t); r["F5j"] = z5.j if z5 is not None else -1
    r["F6"], z6 = level_dalam(P, P.zona_d(si), lvl, d, t); r["F6i"] = z6.i if z6 is not None else -1
    r["F5n"] = sum(z.lo <= lvl <= z.hi and not P.tertutup(z, z.j+1, t-1) for z in P.zona_h1(t).itertuples())
    R.append(r)
R = pd.DataFrame(R); R.to_pickle("fitur_dev.pkl")
q = lambda x: {k: round(v, 2) for k, v in x.dropna().quantile([.1,.25,.5,.75,.9]).items()}
print(f"F1 terisi {R.F1.notna().mean():.1%}; <=2 ATR (target reversal 2/1/8) {(R.F1<=2).mean():.1%}; kuantil {q(R.F1)}")
print(f"F2 terisi {R.F2.notna().mean():.1%}; kuantil {q(R.F2)}")
print(f"#3 H1: {R.F3h1.notna().sum()} event ({R.F3h1.notna().mean():.1%}); bibir = level: {R.F3h1_bibir_level.sum()}; kedalaman {q(R.F3h1)}; posisi close {q(R.F4h1)}")
print(f"   per tahun: {R[R.F3h1.notna()].id.str[:4].value_counts().sort_index().to_dict()}")
print(f"#3 Daily: {R.F3d.notna().sum()} event")
for f in ("F5", "F6"):
    print(f"{f}: " + ", ".join(f"{k}={v} ({v/len(R):.1%})" for k, v in R[f].value_counts().sort_index().items()))
print(f"F5 >1 zona sekaligus: {(R.F5n>1).sum()}")
