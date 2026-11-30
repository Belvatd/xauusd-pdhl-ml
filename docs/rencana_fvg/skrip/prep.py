import sys, pandas as pd, numpy as np
src, out = sys.argv[1], sys.argv[2]
df = pd.read_csv(src, sep="\t", header=0, names=["t","o","h","l","c","mins","vol"])
df["t"] = pd.to_datetime(df["t"]).dt.tz_localize("UTC")
df = df[df["mins"] > 1].reset_index(drop=True)
ny = df["t"].dt.tz_convert("America/New_York")
df["ny"] = ny
df["sess"] = (ny + pd.Timedelta(hours=7)).dt.date
df = df[df["t"] < pd.Timestamp("2025-01-01", tz="UTC")].reset_index(drop=True)
tr = np.maximum(df.h - df.l, np.maximum((df.h - df.c.shift()).abs(), (df.l - df.c.shift()).abs()))
atr = np.full(len(df), np.nan); atr[13] = tr[:14].mean()
for i in range(14, len(df)): atr[i] = (atr[i-1]*13 + tr[i]) / 14
df["atr"] = atr
df["atr_mean120"] = df["atr"].rolling(120).mean()
g = df.groupby("sess").agg(H=("h","max"), L=("l","min"), first=("o","first"))
g["PDH"], g["PDL"] = g["H"].shift(), g["L"].shift()
df = df.join(g[["PDH","PDL","first"]], on="sess")
df["bar_in_sess"] = df.groupby("sess").cumcount()
ev = []
for s, sub in df[df["sess"] >= pd.Timestamp("2016-01-01").date()].groupby("sess"):
    if sub["first"].iloc[0] > sub["PDH"].iloc[0]: continue
    hit = sub[sub.h >= sub.PDH]
    if len(hit): ev.append(hit.index[0])
rows = []
for i in ev:
    b = df.loc[i]; d = 1; lvl = b.PDH
    rows.append(dict(i=i, ts=b.ny, f06=b.atr / b.atr_mean120,
        f07=d*(b.c - df.c[i-6]) / b.atr, f10=d*(b.h - lvl)/b.atr, f09=d*(b.c-lvl)/b.atr))
pd.DataFrame(rows).to_csv(out, index=False)
df.to_pickle(out + ".bars.pkl")
print(len(rows))
