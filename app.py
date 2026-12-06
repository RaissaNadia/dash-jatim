"""
Dashboard Streamlit - Analisis Kekeringan Meteorologis di Tujuh Stasiun Jawa Timur Periode 1990–2025 Menggunakan Percent of Normal Index dan Model RUN
Diadaptasi dari notebook Project_A_FIKS_Kekeringan_Jawa_Timur.ipynb
Jalankan:  streamlit run app.py
cd "C:\MAGANG BMKG DATTIN\dashboard_jatim"
.\.venv\Scripts\python.exe -m streamlit run app.py
"""

import base64
import html
import io
import json
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import plotly.io as pio
import statsmodels.formula.api as smf
import streamlit as st
from scipy import stats
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, silhouette_score
from sklearn.preprocessing import StandardScaler
from jawaban import render_jawaban

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Kekeringan Meteorologis Jawa Timur 1990–2025 berdasar stasiun pengamatan BMKG", page_icon="🌧️", layout="wide")

# ------------------------------------------------------------------
# KONFIGURASI (sama dengan notebook)
# ------------------------------------------------------------------
DEFAULT_FILE = "DataJatimPerStasiun.xlsx"
COLMAP = {"ch_mm": "curah_hujan_bersih"}  # kolom "rain" tidak dipakai
NORMAL_START, NORMAL_END = 1991, 2020
WET_DAY_MM = 1.0
MISSING_CODES = [8888, 9999, -999, -99]
MIN_DAYS_FRAC = 0.80
MIN_NORMAL_MM = 50
MIN_YEARS_NORMAL = 20
MIN_RUN = 2
SUSPECT_ZERO_RUN = 30
SUSPECT_MONTHS = [12, 1, 2, 3]
EXTREME_MM = 150
OTHER_WET_MM = 20
EXTREME_REPEAT = 3
WET_SEASON = [11, 12, 1, 2, 3, 4]
DRY_SEASON = [5, 6, 7, 8, 9, 10]
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
# Batas kategori PNI mengacu pada Nohegar et al. (2015)
PNI_BINS = [
    -np.inf,
    40,
    55,
    80,
    110,
    np.inf
]

PNI_LABELS = [
    "Amat Sangat Kering",
    "Sangat Kering",
    "Cukup Kering",
    "Normal",
    "Cukup Basah"
]


# ------------------------------------------------------------------
# FUNGSI BANTU
# ------------------------------------------------------------------
def run_lengths(mask):
    runs, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            runs.append((i, j - i + 1))
            i = j + 1
        else:
            i += 1
    return runs


def find_col(cols, exact, partial):
    for c in cols:
        if c in exact:
            return c
    for c in cols:
        if any(k in c for k in partial):
            return c
    return None


def to_num(s):
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        s = s.astype(str).str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


def parse_dates(s):
    d = pd.to_datetime(s, errors="coerce")
    if d.isna().mean() > 0.2:
        d2 = pd.to_datetime(s, errors="coerce", dayfirst=True)
        if d2.isna().mean() < d.isna().mean():
            d = d2
    return d


# ------------------------------------------------------------------
# PEMUATAN & PEMBERSIHAN DATA
# ------------------------------------------------------------------
@st.cache_data(show_spinner="Membaca & membersihkan data...")
def load_data(file_bytes: bytes):
    xls = pd.ExcelFile(io.BytesIO(file_bytes))
    frames = []
    for sh in xls.sheet_names:
        raw = xls.parse(sh)
        if raw.empty:
            continue
        raw.columns = [str(c).strip().lower() for c in raw.columns]
        cols = list(raw.columns)
        c_date = find_col(cols, ["date", "tanggal"], ["date", "tanggal", "tgl"])
        c_ch = COLMAP.get("ch_mm") or find_col(cols, ["ch", "rr"], ["curah", "precip"])
        if c_ch not in cols:
            c_ch = find_col(cols, ["ch", "rr"], ["curah", "precip"])
        c_lon = find_col(cols, ["lon"], ["lon", "bujur"])
        c_lat = find_col(cols, ["lat"], ["lat", "lintang"])
        if c_date is None or c_ch is None:
            raise ValueError(f"Sheet {sh}: kolom tanggal/hujan tidak terdeteksi. Kolom: {cols}")
        df = pd.DataFrame({"date": raw[c_date], "ch_mm": to_num(raw[c_ch])})
        df["lon"] = to_num(raw[c_lon]) if c_lon else np.nan
        df["lat"] = to_num(raw[c_lat]) if c_lat else np.nan
        df["station"] = sh.strip().upper()
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    n_raw = len(raw)

    raw["date"] = parse_dates(raw["date"])
    raw = raw.dropna(subset=["date"])
    raw["date"] = raw["date"].dt.normalize()
    raw.loc[raw["ch_mm"].isin(MISSING_CODES), "ch_mm"] = np.nan
    raw.loc[raw["ch_mm"] < 0, "ch_mm"] = np.nan
    raw = raw.drop_duplicates(["station", "date"], keep="first")

    coords = raw.groupby("station")[["lon", "lat"]].first().reset_index()

    parts = []
    for stn, g in raw.groupby("station"):
        g = g.set_index("date").sort_index()
        full = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(full)
        g["station"] = stn
        g.index.name = "date"
        parts.append(g.reset_index()[["station", "date", "ch_mm"]])
    daily = pd.concat(parts, ignore_index=True).merge(coords, on="station", how="left")

    # blok nol panjang (audit saja)
    sus = []
    for stn, g in daily.groupby("station"):
        g = g.reset_index(drop=True)
        z = (g["ch_mm"] == 0).values
        for s0, L in run_lengths(z):
            if L >= SUSPECT_ZERO_RUN and g["date"].iloc[s0 + L // 2].month in SUSPECT_MONTHS:
                sus.append(dict(station=stn, mulai=g["date"].iloc[s0],
                                selesai=g["date"].iloc[s0 + L - 1], hari=L))
    suspect = pd.DataFrame(sus, columns=["station", "mulai", "selesai", "hari"])

    qa = daily.groupby("station").agg(
        awal=("date", "min"), akhir=("date", "max"), n_hari=("ch_mm", "size"),
        n_kosong=("ch_mm", lambda s: s.isna().sum()),
        n_nol=("ch_mm", lambda s: (s == 0).sum()),
        ch_maks_mm=("ch_mm", "max"))
    qa["pct_kosong"] = (qa["n_kosong"] / qa["n_hari"] * 100).round(2)
    qa["pct_nol_dari_valid"] = (qa["n_nol"] / (qa["n_hari"] - qa["n_kosong"]) * 100).round(1)

    dv = daily.dropna(subset=["ch_mm"]).copy()
    dv["bulan"] = dv["date"].dt.month
    dv["nol"] = (dv["ch_mm"] == 0).astype(int)
    zero_pivot = dv.pivot_table(index="station", columns="bulan", values="nol", aggfunc="mean") * 100
    zero_pivot.columns = [BULAN[c - 1] for c in zero_pivot.columns]

    # audit ekstrem
    wide_d = daily.pivot(index="date", columns="station", values="ch_mm")
    ext = []
    for stn in wide_d.columns:
        for dt, v in wide_d[stn][wide_d[stn] >= EXTREME_MM].items():
            others = wide_d.loc[dt].drop(stn)
            ext.append(dict(station=stn, tanggal=dt, bulan=dt.month, ch_mm=v,
                            stasiun_lain_maks=others.max(),
                            stasiun_lain_basah=int((others >= OTHER_WET_MM).sum())))
    ext = pd.DataFrame(ext, columns=["station", "tanggal", "bulan", "ch_mm",
                                     "stasiun_lain_maks", "stasiun_lain_basah"])
    if len(ext):
        ext = ext.sort_values("ch_mm", ascending=False).reset_index(drop=True)
    ext["kemarau"] = ext["bulan"].isin(DRY_SEASON)
    ext["sendirian"] = ext["stasiun_lain_basah"] == 0
    ext["n_nilai_sama"] = ext.groupby(["station", "ch_mm"])["ch_mm"].transform("size") if len(ext) else []
    ext["berulang"] = ext["n_nilai_sama"] >= EXTREME_REPEAT
    ext["curiga"] = ext["sendirian"] | ext["berulang"]

    flag_keys = set(zip(ext.loc[ext["curiga"], "station"], ext.loc[ext["curiga"], "tanggal"]))
    daily["ekstrem_curiga"] = [(s, d) in flag_keys for s, d in zip(daily["station"], daily["date"])]

    meta = dict(n_raw=n_raw)
    return daily, coords, suspect, qa, zero_pivot, ext, meta


# ------------------------------------------------------------------
# ANALISIS BULANAN / PNI
# ------------------------------------------------------------------
def monthly_table(d):
    m = d.groupby(["station", "ym"]).agg(total=("ch_mm", "sum"), n_valid=("ch_mm", "count")).reset_index()
    m["dim"] = m["ym"].dt.days_in_month
    m.loc[m["n_valid"] < MIN_DAYS_FRAC * m["dim"], "total"] = np.nan
    w = m.pivot(index="ym", columns="station", values="total")
    w = w.reindex(pd.period_range(w.index.min(), w.index.max(), freq="M"))
    w.index.name = "ym"
    ml = w.reset_index().melt(id_vars="ym", var_name="station", value_name="total")
    ml["year"] = ml["ym"].dt.year
    ml["month"] = ml["ym"].dt.month
    return ml


def agg_period(df, months, key, need):
    d = df[df["month"].isin(months)].copy()
    d["key"] = key(d)
    g = d.groupby(["station", "key"]).agg(total=("total", "sum"), n=("total", "count")).reset_index()
    g.loc[g["n"] < need, "total"] = np.nan
    return g


def pni_table(g):
    b = g[(g["key"] >= NORMAL_START) & (g["key"] <= NORMAL_END)].groupby("station")["total"].agg(["mean", "count"])
    b.loc[b["count"] < MIN_YEARS_NORMAL, "mean"] = np.nan
    g = g.merge(b["mean"].rename("normal"), left_on="station", right_index=True, how="left")
    g["pni"] = g["total"] / g["normal"] * 100
    return g


@st.cache_data(show_spinner="Menghitung PNI, episode RUN, dan dry spell...")
def core_analysis(daily: pd.DataFrame, run_pct: int, kategori_basis: str):
    daily = daily.copy()
    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month
    daily["ym"] = daily["date"].dt.to_period("M")

    monl = monthly_table(daily)
    base = monl[(monl["year"] >= NORMAL_START) & (monl["year"] <= NORMAL_END)]
    nm = base.groupby(["station", "month"])["total"].agg(["mean", "count"]).reset_index()
    nm.loc[nm["count"] < MIN_YEARS_NORMAL, "mean"] = np.nan
    nm = nm.rename(columns={"mean": "normal"}).drop(columns="count")
    monl = monl.merge(nm, on=["station", "month"], how="left")

    monl["pni"] = monl["total"] / monl["normal"] * 100
    monl["pni_ok"] = monl["pni"].where(monl["normal"] > 0)
    monl["normal_rendah"] = monl["normal"].lt(MIN_NORMAL_MM)
    monl["pni_andal"] = monl["pni"].where(monl["normal"] >= MIN_NORMAL_MM)
    monl["kategori_semua"] = pd.cut(monl["pni_ok"], bins=PNI_BINS, labels=PNI_LABELS, right=False)
    monl["kategori_andal"] = pd.cut(monl["pni_andal"], bins=PNI_BINS, labels=PNI_LABELS, right=False)
    monl["pni_kat"] = monl["pni_andal"] if kategori_basis == "andal" else monl["pni_ok"]
    monl["kategori"] = monl["kategori_andal"] if kategori_basis == "andal" else monl["kategori_semua"]

    annual = pni_table(agg_period(monl, list(range(1, 13)), lambda d: d["year"], 12))
    wet = pni_table(agg_period(monl, WET_SEASON, lambda d: d["year"] + (d["month"] >= 11).astype(int), 6))
    dry = pni_table(agg_period(monl, DRY_SEASON, lambda d: d["year"], 6))

    # Model RUN
    thr = (base.groupby(["station", "month"])["total"]
           .apply(lambda s: np.nanpercentile(s.dropna(), run_pct) if s.notna().sum() >= MIN_YEARS_NORMAL else np.nan)
           .rename("x0").reset_index())
    monl = monl.merge(thr, on=["station", "month"], how="left").sort_values(["station", "ym"]).reset_index(drop=True)

    eps = []
    for stn, g in monl.groupby("station"):
        g = g.reset_index(drop=True)
        x, t = g["total"].values, g["x0"].values
        below = (~np.isnan(x)) & (~np.isnan(t)) & (x < t)
        for s0, L in run_lengths(below):
            if L >= MIN_RUN:
                D = float(np.sum(t[s0:s0 + L] - x[s0:s0 + L]))
                eps.append(dict(station=stn, mulai=g["ym"][s0], selesai=g["ym"][s0 + L - 1],
                                L_bulan=L, D_mm=round(D, 1), I_mm_per_bulan=round(D / L, 1)))
    episodes = pd.DataFrame(eps, columns=["station", "mulai", "selesai", "L_bulan", "D_mm", "I_mm_per_bulan"])
    if len(episodes):
        episodes = episodes.sort_values("D_mm", ascending=False).reset_index(drop=True)
        rank_run = (episodes.groupby("station")
                    .agg(jumlah_episode=("L_bulan", "size"), durasi_maks_bulan=("L_bulan", "max"),
                         defisit_maks_mm=("D_mm", "max"), intensitas_rata2=("I_mm_per_bulan", "mean"))
                    .reset_index().sort_values(["jumlah_episode", "durasi_maks_bulan"], ascending=False))
    else:
        rank_run = pd.DataFrame(columns=["station", "jumlah_episode", "durasi_maks_bulan",
                                         "defisit_maks_mm", "intensitas_rata2"])

    # Dry spell
    ds = []
    for stn, g in daily.groupby("station"):
        g = g.reset_index(drop=True)
        dry_m = ((g["ch_mm"] < WET_DAY_MM) & g["ch_mm"].notna()).values
        for s0, L in run_lengths(dry_m):
            ds.append(dict(station=stn, mulai=g["date"][s0], selesai=g["date"][s0 + L - 1], hari=L))
    dryspell = pd.DataFrame(ds, columns=["station", "mulai", "selesai", "hari"])
    dryspell["tahun"] = dryspell["mulai"].dt.year
    annual_cdd = dryspell.groupby(["station", "tahun"])["hari"].max().unstack(0)

    return monl, nm, annual, wet, dry, episodes, rank_run, dryspell, annual_cdd


# ------------------------------------------------------------------
# REGRESI LOGISTIK
# ------------------------------------------------------------------
def hosmer_lemeshow(y, p, g=10):
    t = pd.DataFrame({"y": y, "p": p})
    t["bin"] = pd.qcut(t["p"], g, duplicates="drop")
    a = t.groupby("bin").agg(obs=("y", "sum"), exp=("p", "sum"), n=("y", "count"))
    hl = (((a["obs"] - a["exp"]) ** 2) / (a["exp"] * (1 - a["exp"] / a["n"]))).sum()
    dof = len(a) - 2
    return hl, dof, stats.chi2.sf(hl, dof)


@st.cache_data(show_spinner="Melatih regresi logistik (butuh beberapa detik)...")
def logistic_analysis(daily: pd.DataFrame):
    d = daily.dropna(subset=["ch_mm"]).sort_values(["station", "date"]).copy()
    d["year"] = d["date"].dt.year
    d["month"] = d["date"].dt.month
    d["wet"] = (d["ch_mm"] >= WET_DAY_MM).astype(int)
    d["prev_wet"] = d.groupby("station")["wet"].shift(1)
    d["gap"] = d.groupby("station")["date"].diff().dt.days
    d.loc[d["gap"] != 1, "prev_wet"] = np.nan
    d = d.dropna(subset=["prev_wet"]).copy()
    d["prev_wet"] = d["prev_wet"].astype(int)
    d["dekade"] = (d["year"] - 2005) / 10.0
    d["grp"] = pd.factorize(d["station"] + d["year"].astype(str))[0]

    stations = sorted(d["station"].unique())
    ref_st = "JUANDA" if "JUANDA" in stations else stations[0]
    formula = (f"wet ~ C(month, Treatment(reference=1)) + "
               f"C(station, Treatment(reference='{ref_st}')) + dekade + prev_wet")

    m_full = smf.logit(formula, data=d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d["grp"].values})
    m_null = smf.logit("wet ~ 1", data=d).fit(disp=0)

    ci = m_full.conf_int()
    orr = pd.DataFrame({"OR": np.exp(m_full.params), "CI_low": np.exp(ci[0]),
                        "CI_high": np.exp(ci[1]), "p_value": m_full.pvalues})
    orr.index = (orr.index.str.replace(r"C\(month, Treatment\(reference=1\)\)\[T\.", "bulan_", regex=True)
                 .str.replace(r"C\(station, Treatment\(reference='.*?'\)\)\[T\.", "stasiun_", regex=True)
                 .str.replace("]", "", regex=False))

    LR = 2 * (m_full.llf - m_null.llf)
    df_lr = int(m_full.df_model)
    hl, dof, p_hl = hosmer_lemeshow(d["wet"].values, m_full.predict(d).values)

    tr, te = d[d["year"] <= 2015], d[d["year"] > 2015]
    m_tr = smf.logit(formula, data=tr).fit(disp=0)
    pt = m_tr.predict(te)
    auc = roc_auc_score(te["wet"], pt)
    fpr, tpr, thrs = roc_curve(te["wet"], pt)
    best = thrs[np.argmax(tpr - fpr)]
    tn, fp, fn, tp = confusion_matrix(te["wet"], (pt >= best).astype(int)).ravel()

    mo = orr[orr.index.str.startswith("bulan_")].copy()
    mo["bulan"] = [BULAN[int(i.split("_")[1]) - 1] for i in mo.index]
    mo = pd.concat([pd.DataFrame({"OR": [1.0], "bulan": ["Jan"]}), mo[["OR", "bulan"]]]).reset_index(drop=True)

    summary = dict(nobs=int(m_full.nobs), ref_st=ref_st, LR=LR, df_lr=df_lr, p_lr=stats.chi2.sf(LR, df_lr),
                   r2=1 - m_full.llf / m_null.llf, hl=hl, hl_dof=dof, p_hl=p_hl, auc=auc, cutoff=best,
                   acc=(tp + tn) / (tp + tn + fp + fn), sens=tp / (tp + fn), spec=tn / (tn + fp))
    return orr, mo, fpr, tpr, summary


# ------------------------------------------------------------------
# KORESPONDENSI, TREN, KLASTER, KETAHANAN
# ------------------------------------------------------------------
def correspondence_analysis(N):
    N = np.asarray(N, float)
    n = N.sum()
    P = N / n
    r, c = P.sum(1), P.sum(0)
    S = np.diag(1 / np.sqrt(r)) @ (P - np.outer(r, c)) @ np.diag(1 / np.sqrt(c))
    U, sv, Vt = np.linalg.svd(S, full_matrices=False)
    inertia = sv ** 2
    F = np.diag(1 / np.sqrt(r)) @ U * sv
    G = np.diag(1 / np.sqrt(c)) @ Vt.T * sv
    return F, G, inertia


def run_ca(ct):
    ct = ct.loc[ct.sum(1) > 0, ct.sum(0) > 0]
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    F, G, inertia = correspondence_analysis(ct.values)
    pct = inertia / inertia.sum() * 100
    if F.shape[1] < 2:
        F = np.hstack([F, np.zeros((F.shape[0], 1))])
        G = np.hstack([G, np.zeros((G.shape[0], 1))])
        pct = np.append(pct, 0.0)
    return ct, F, G, pct, dict(chi2=chi2, p=p, dof=dof, v=v)


def ca_figure(ct, F, G, pct, title, row_name):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=F[:, 0], y=F[:, 1], mode="markers+text", text=list(ct.index),
                             textposition="top center", name=row_name,
                             marker=dict(size=11, color="#0B4F6C")))
    fig.add_trace(go.Scatter(x=G[:, 0], y=G[:, 1], mode="markers+text", text=list(ct.columns),
                             textposition="top center", name="Kategori PNI",
                             marker=dict(size=11, color="#E8871E", symbol="square")))
    fig.add_hline(y=0, line_color="grey", line_width=0.6)
    fig.add_vline(x=0, line_color="grey", line_width=0.6)
    fig.update_layout(title=f"{title} (Dim1 {pct[0]:.1f}%, Dim2 {pct[1]:.1f}%)", height=540,
                      xaxis_title="Dimensi 1", yaxis_title="Dimensi 2")
    return fig


def trend_analysis(annual, annual_cdd):
    rows = []
    for stn, g in annual.groupby("station"):
        s = g.dropna(subset=["total"]).set_index("key")["total"]
        if len(s) >= 10:
            tau, p = stats.kendalltau(s.index, s.values)
            sl = stats.theilslopes(s.values, s.index.values)[0]
            nor = g["normal"].iloc[0]
            rows.append(dict(station=stn, variabel="CH tahunan (mm)", n_tahun=len(s), tau=round(tau, 3),
                             p_value=round(p, 4), sen_slope_per_tahun=round(sl, 2),
                             persen_per_dekade_dari_normal=round(sl * 10 / nor * 100, 2) if nor == nor else np.nan))
    for stn in annual_cdd.columns:
        s = annual_cdd[stn].dropna()
        s = s[s.index <= s.index.max() - 1] if len(s) > 10 else s
        if len(s) >= 10:
            tau, p = stats.kendalltau(s.index, s.values)
            sl = stats.theilslopes(s.values, s.index.values)[0]
            rows.append(dict(station=stn, variabel="Dry spell maks (hari)", n_tahun=len(s), tau=round(tau, 3),
                             p_value=round(p, 4), sen_slope_per_tahun=round(sl, 2),
                             persen_per_dekade_dari_normal=np.nan))
    trend = pd.DataFrame(rows)
    if len(trend):
        trend["signifikan_5pct"] = trend["p_value"] < 0.05
        trend["p_bonferroni"] = (trend["p_value"] * trend.groupby("variabel")["p_value"].transform("size")).clip(upper=1).round(4)
        trend["signifikan_bonferroni"] = trend["p_bonferroni"] < 0.05
    return trend


def station_clusters(daily, annual, wet, dry, annual_cdd, monl):
    feat = pd.DataFrame(index=sorted(daily["station"].unique()))
    feat["CH_tahunan_mm"] = annual.groupby("station")["total"].mean()
    feat["CV_CH_tahunan"] = annual.groupby("station")["total"].agg(lambda s: s.std() / s.mean())
    w_m, d_m = wet.groupby("station")["total"].mean(), dry.groupby("station")["total"].mean()
    feat["porsi_musim_hujan_pct"] = w_m / (w_m + d_m) * 100
    feat["frek_hari_hujan_pct"] = daily.groupby("station")["ch_mm"].apply(lambda s: (s.dropna() >= WET_DAY_MM).mean() * 100)
    feat["dry_spell_maks_rata2"] = annual_cdd.mean()
    feat["bulan_kering_pct"] = monl.groupby("station")["pni_kat"].apply(lambda s: (s.dropna() < 80).mean() * 100)
    feat = feat.fillna(feat.mean())
    Xs = StandardScaler().fit_transform(feat.values)
    n_st = len(feat)
    best_k, best_s, sil = 2, -1, {}
    if n_st >= 4:
        for k in range(2, min(5, n_st)):
            lab = KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(Xs)
            sc = silhouette_score(Xs, lab)
            sil[k] = sc
            if sc > best_s:
                best_k, best_s = k, sc
        feat["klaster"] = KMeans(n_clusters=best_k, n_init=20, random_state=42).fit_predict(Xs) + 1
    else:
        feat["klaster"] = 1
    return feat, Xs, best_k, best_s, sil


def annual_totals(ml):
    g = ml.groupby(["station", "year"]).agg(total=("total", "sum"), n=("total", "count")).reset_index()
    g.loc[g["n"] < 12, "total"] = np.nan
    return g.dropna(subset=["total"])


def run_episodes_simple(ml, run_pct):
    b = ml[(ml["year"] >= NORMAL_START) & (ml["year"] <= NORMAL_END)]
    thr_ = (b.groupby(["station", "month"])["total"]
            .apply(lambda s: np.nanpercentile(s.dropna(), run_pct) if s.notna().sum() >= MIN_YEARS_NORMAL else np.nan)
            .rename("x0").reset_index())
    m = ml.merge(thr_, on=["station", "month"], how="left").sort_values(["station", "ym"])
    out = []
    for stn, g in m.groupby("station"):
        g = g.reset_index(drop=True)
        x, t = g["total"].values, g["x0"].values
        below = (~np.isnan(x)) & (~np.isnan(t)) & (x < t)
        for s0, L in run_lengths(below):
            if L >= MIN_RUN:
                D = float(np.sum(t[s0:s0 + L] - x[s0:s0 + L]))
                out.append(dict(station=stn, mulai=str(g["ym"][s0]), selesai=str(g["ym"][s0 + L - 1]),
                                L_bulan=L, D_mm=round(D, 1)))
    out = pd.DataFrame(out, columns=["station", "mulai", "selesai", "L_bulan", "D_mm"])
    return out.sort_values("D_mm", ascending=False).reset_index(drop=True)


def trend_one(at, label, year_max=None):
    rows = []
    for stn, g in at.groupby("station"):
        s = g.set_index("year")["total"]
        if year_max:
            s = s[s.index <= year_max]
        if len(s) >= 10:
            tau, p = stats.kendalltau(s.index, s.values)
            sl = stats.theilslopes(s.values, s.index.values)[0]
            rows.append({"station": stn, f"slope_{label}": round(sl, 2), f"p_{label}": round(p, 4)})
    return pd.DataFrame(rows).set_index("station")


@st.cache_data(show_spinner="Menjalankan uji ketahanan...")

def sensitivity_analysis(daily: pd.DataFrame, run_pct: int):
    d = daily.copy()
    d["ym"] = d["date"].dt.to_period("M")
    d_b = d.copy()
    d_b.loc[d_b["ekstrem_curiga"], "ch_mm"] = np.nan
    ml_a, ml_b = monthly_table(d), monthly_table(d_b)

    # Skenario D = B + C (ekstrem curiga dikosongkan DAN tahun 2023-2025 dibuang)
    d_d = d_b[d_b["date"].dt.year <= 2022]
    ml_d = monthly_table(d_d)

    sens = pd.concat([trend_one(annual_totals(ml_a), "semua"),
                      trend_one(annual_totals(ml_b), "tanpa_curiga"),
                      trend_one(annual_totals(ml_a), "hingga2022", year_max=2022),
                      trend_one(annual_totals(ml_d), "D")], axis=1)

    def status(r):
        a, b, c = r["p_semua"] < 0.05, r["p_tanpa_curiga"] < 0.05, r["p_hingga2022"] < 0.05
        if a and b and c:
            return "tahan: signifikan di ketiga skenario"
        if a:
            return "rapuh: signifikan di data penuh, tidak di semua skenario"
        if b or c:
            return "berubah: signifikan hanya di sebagian skenario"
        return "tidak signifikan di semua skenario"

    if len(sens):
        sens["status"] = sens.apply(status, axis=1)

    ep_a = run_episodes_simple(ml_a, run_pct)
    ep_b = run_episodes_simple(ml_b, run_pct)
    ep_d = run_episodes_simple(ml_d, run_pct)
    top_a = set(zip(ep_a.head(10)["station"], ep_a.head(10)["mulai"]))
    top_b = set(zip(ep_b.head(10)["station"], ep_b.head(10)["mulai"]))
    top_d = set(zip(ep_d.head(10)["station"], ep_d.head(10)["mulai"]))
    return sens, ep_a, ep_b, len(top_a & top_b), len(top_a & top_d)

def dryspell_explorer(daily, episodes, stations, key="ds"):
    c1, c2, c3 = st.columns([2, 2, 3], gap="medium")
    stn = c1.selectbox("Stasiun", stations, key=f"{key}_stn")
    mode = c2.radio("Resolusi", ["Bulanan", "Tahunan"], horizontal=True, key=f"{key}_mode")
    thr = c3.slider("Tandai dry spell ≥ (hari)", 10, 90, 30, step=5, key=f"{key}_thr")

    dd = daily.loc[daily["station"] == stn, ["date", "ch_mm"]].sort_values("date").copy()
    dd["dry"] = (dd["ch_mm"] < WET_DAY_MM) & dd["ch_mm"].notna()
    dd["run"] = dd.groupby((~dd["dry"]).cumsum())["dry"].cumsum()  # panjang spell berjalan
    per = "M" if mode == "Bulanan" else "Y"
    s = dd.groupby(dd["date"].dt.to_period(per))["run"].max().astype(float)
    s.index = pd.DatetimeIndex(s.index.to_timestamp())

    xs = [t.to_pydatetime() for t in s.index]
    fig = go.Figure()

    # blok episode RUN (shape, bukan add_vrect, supaya tidak mengganggu tipe sumbu)
    e = episodes[episodes["station"] == stn]
    for _, r in e.iterrows():
        fig.add_shape(type="rect", xref="x", yref="paper",
                      x0=r["mulai"].to_timestamp().to_pydatetime(),
                      x1=r["selesai"].to_timestamp(how="end").to_pydatetime(),
                      y0=0, y1=1, fillcolor="rgba(255,160,0,.20)", line_width=0, layer="below")

    fig.add_trace(go.Scatter(x=xs, y=s.values, mode="lines", name="Dry spell terpanjang",
                             line=dict(color="#8D6E63", width=1.8),
                             hovertemplate="%{x|%b %Y}<br>Dry spell: %{y:.0f} hari<extra></extra>"))
    # trace legenda untuk blok RUN (pakai tanggal asli, y kosong)
    fig.add_trace(go.Scatter(x=[xs[0]], y=[None], mode="markers", name="Episode RUN (defisit)",
                             marker=dict(size=12, color="rgba(255,160,0,.5)", symbol="square")))
    mid = s[(s >= thr) & (s <= 60)]
    ext_ = s[s > 60]
    fig.add_trace(go.Scatter(x=[t.to_pydatetime() for t in mid.index], y=mid.values, mode="markers",
                             name=f"≥ {thr} hari (berpotensi kering)",
                             marker=dict(size=9, color="#EF6C00", line=dict(color="white", width=1)),
                             hovertemplate="%{x|%b %Y}<br>%{y:.0f} hari<extra></extra>"))
    fig.add_trace(go.Scatter(x=[t.to_pydatetime() for t in ext_.index], y=ext_.values, mode="markers",
                             name="> 60 hari (ekstrem)",
                             marker=dict(size=11, color="#B71C1C", line=dict(color="white", width=1)),
                             hovertemplate="%{x|%b %Y}<br>%{y:.0f} hari<extra></extra>"))
    fig.add_shape(type="line", xref="paper", yref="y", x0=0, x1=1, y0=60, y1=60,
                  line=dict(color="#B71C1C", width=1, dash="dot"))

    xmax = s.index.max()
    xmin_view = max(s.index.min(), xmax - pd.DateOffset(years=10))
    fig.update_xaxes(type="date", rangeslider=dict(visible=True, thickness=0.09),
                     range=[xmin_view.strftime("%Y-%m-%d"),
                            (xmax + pd.DateOffset(months=1)).strftime("%Y-%m-%d")])
    fig.update_yaxes(title="Hari kering berturut-turut", rangemode="tozero")
    fig.update_layout(height=520, dragmode="pan", hovermode="x unified", margin=dict(l=60, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.08, x=0))
    st.plotly_chart(fig, theme=None, use_container_width=True, config={"scrollZoom": True})

    k1, k2, k3 = st.columns(3)
    k1.metric("Dry spell terpanjang", f"{int(s.max())} hari")
    k2.metric(f"Periode ≥ {thr} hari", int((s >= thr).sum()))
    k3.metric("Periode > 60 hari", int((s > 60).sum()))
    st.caption("Geser dengan drag atau slider di bawah grafik, zoom dengan scroll. "
               "Hari kering = CH < 1 mm. Blok oranye = episode RUN pada stasiun terpilih.")

# ==================================================================
# TAMPILAN: tema, CSS, dan fungsi pembantu
# ==================================================================
ASSETS = Path(__file__).parent / "assets"
CAT_COLORS = {
    PNI_LABELS[0]: "#C62828",  # Amat Sangat Kering
    PNI_LABELS[1]: "#EF6C00",  # Sangat Kering
    PNI_LABELS[2]: "#F9A825",  # Cukup Kering
    PNI_LABELS[3]: "#9CCC65",  # Normal
    PNI_LABELS[4]: "#2E7D32"   # Cukup Basah
}
NAME_KEYS = {"nama", "name", "kabupaten", "kab_kota", "kabkot", "nm_kabkota", "wadmkk", "nama_kab", "kab", "kota"}

pio.templates["jatim"] = go.layout.Template(layout=dict(
    font=dict(family="Poppins, sans-serif", color="#4A2C00"),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=["#F57C00", "#FBC02D", "#C62828", "#2E7D32", "#6D4C41", "#0277BD", "#8E24AA"]))
pio.templates.default = "jatim"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
.stApp {font-family:'Poppins',sans-serif; color:#4A2C00;
  background: radial-gradient(circle at 12% 8%, #FFF9E6 0%, #FFEBB0 42%, #FFD27F 100%);}
header[data-testid="stHeader"] {background:transparent;}
#MainMenu, footer {visibility:hidden;}
.block-container {padding-top:1.1rem; padding-bottom:2rem; max-width:100% !important;
  padding-left:2.2rem !important; padding-right:2.2rem !important;}
h1,h2,h3,h4 {color:#4A2C00; font-family:'Poppins',sans-serif;}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {background:linear-gradient(180deg,#FFB62E 0%,#FF9A1F 55%,#F07F0C 100%);
  border-radius:0 28px 28px 0; box-shadow:4px 0 24px rgba(180,100,0,.25);}
section[data-testid="stSidebar"] button[kind="header"] svg {color:#fff;}
.sb-logo {width:84px;height:84px;border-radius:50%;background:#fff;margin:6px auto 12px auto;display:flex;
  align-items:center;justify-content:center;box-shadow:0 6px 14px rgba(120,60,0,.25);overflow:hidden;}
.sb-logo img {width:66px;height:66px;object-fit:contain;}
.sb-logo span {font-weight:700;color:#0B5394;font-size:18px;}
.sb-title {color:#fff;text-align:center;font-weight:700;font-size:21px;line-height:1.25;}
.sb-sub {color:rgba(255,255,255,.92);text-align:center;font-size:12.5px;margin:6px 0 14px 0;}
[class*="st-key-nav_"] button {background:rgba(255,255,255,.16);border:none;border-radius:14px;padding:10px 14px;
  justify-content:flex-start;box-shadow:none;transition:all .15s;}
[class*="st-key-nav_"] button p {color:#fff;font-weight:500;text-align:left;}
[class*="st-key-nav_"] button:hover {background:rgba(255,255,255,.30);border:none;}
[class*="st-key-nav_"] button[kind="primary"], [class*="st-key-nav_"] button[data-testid="stBaseButton-primary"] {
  background:#fff;box-shadow:0 4px 12px rgba(120,60,0,.25);}
[class*="st-key-nav_"] button[kind="primary"] p, [class*="st-key-nav_"] button[data-testid="stBaseButton-primary"] p {
  color:#E65100;font-weight:700;}
section[data-testid="stSidebar"] [data-testid="stExpander"] {background:rgba(255,255,255,.93);border:none;border-radius:16px;}

/* ---------- Kartu ---------- */
div[class*="st-key-card"] {background:rgba(255,255,255,.80);border-radius:22px;padding:16px 20px;
  box-shadow:0 8px 22px rgba(196,120,0,.16);border:1px solid rgba(255,255,255,.75);backdrop-filter:blur(6px);}
.card-t {font-weight:600;font-size:16px;color:#4A2C00;margin-bottom:8px;display:flex;align-items:center;gap:8px;}
.card-t .dot {width:30px;height:30px;border-radius:50%;background:#FFA726;color:#fff;display:inline-flex;
  align-items:center;justify-content:center;font-size:15px;}
.hdr {display:flex;align-items:center;gap:16px;background:linear-gradient(90deg,#FFF3C4,#FFE29A);
  border-radius:24px;padding:14px 22px;box-shadow:0 8px 22px rgba(196,120,0,.20);border:1px solid rgba(255,255,255,.8);}
.hdr-ic {font-size:46px;line-height:1;}
.hdr-t {font-weight:700;font-size:25px;line-height:1.2;color:#3E2400;}
.hdr-s {font-size:11.5px;color:#6B4200;margin-top:4px;}
.logos {display:flex;align-items:center;justify-content:center;gap:16px;background:#fff;border-radius:24px;
  padding:10px 18px;box-shadow:0 8px 22px rgba(196,120,0,.16);height:84px;}
.logos img {height:50px;width:auto;object-fit:contain;}
.logos .sep {width:1.5px;height:50px;background:#D8C9A8;flex:none;}
.lg-item {display:flex;align-items:center;gap:9px;}
.lg-item span {font-weight:700;font-size:11.5px;line-height:1.3;color:#6B4200;letter-spacing:.2px;}
.kpi {display:flex;align-items:center;gap:16px;background:linear-gradient(135deg,#FFF3C9,#FFDD8C);
  border-radius:22px;padding:16px 20px;box-shadow:0 8px 22px rgba(196,120,0,.18);border:1px solid rgba(255,255,255,.8);}
.kpi-ic {width:54px;height:54px;border-radius:50%;background:#FFA726;color:#fff;display:flex;align-items:center;
  justify-content:center;font-size:26px;flex:none;box-shadow:0 4px 10px rgba(230,120,0,.35);}
.kpi-l {font-size:13px;color:#6B4200;font-weight:500;}
.kpi-v {font-size:29px;font-weight:700;color:#3E2400;line-height:1.15;}
ul.ins {margin:0;padding-left:0;list-style:none;}
ul.ins li {position:relative;padding-left:20px;margin-bottom:9px;font-size:13.5px;line-height:1.5;color:#4A2C00;}
ul.ins li::before {content:"";position:absolute;left:2px;top:8px;width:8px;height:8px;border-radius:50%;background:#FB8C00;}

/* ---------- Tab berbentuk pil ---------- */
.stTabs [role="tablist"], .stTabs [data-baseweb="tab-list"] {gap:8px;flex-wrap:wrap;border-bottom:none;background:transparent;}
.stTabs button[role="tab"], .stTabs [data-baseweb="tab"] {background:rgba(255,255,255,.85);border-radius:999px;padding:7px 16px;height:auto;
  border:1px solid rgba(240,140,0,.28);}
.stTabs button[role="tab"] p, .stTabs [data-baseweb="tab"] p {color:#6B4200;font-weight:500;font-size:13.5px;}
.stTabs button[aria-selected="true"], .stTabs [aria-selected="true"] {background:linear-gradient(90deg,#FFA726,#FB8C00);border-color:#FB8C00;}
.stTabs [aria-selected="true"] p {color:#fff !important;font-weight:600;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display:none;}
.stTabs [data-baseweb="tab-panel"] {background:transparent;padding-top:14px;}
</style>
"""


def img_b64(name):
    p = ASSETS / name
    if p.exists():
        return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()
    return None


def card_title(icon, text):
    return f'<div class="card-t"><span class="dot">{icon}</span><span>{text}</span></div>'


def kpi_card(icon, label, value):
    return (f'<div class="kpi"><div class="kpi-ic">{icon}</div><div><div class="kpi-l">{label}</div>'
            f'<div class="kpi-v">{value}</div></div></div>')


def _flat(c):
    if len(c) and isinstance(c[0], (int, float)):
        yield c
        return
    for x in c:
        yield from _flat(x)


@st.cache_resource(show_spinner=False)
def load_geojson():
    """Opsional: assets/jatim.geojson (batas kabupaten/kota). Mengembalikan None bila tidak ada."""
    p = ASSETS / "jatim.geojson"
    if not p.exists():
        return None
    try:
        gj = json.loads(p.read_text(encoding="utf8"))
        names, cents = [], []
        for i, f in enumerate(gj["features"]):
            props = f.get("properties") or {}
            f["properties"] = props
            props["__id"] = str(i)
            nm = next((str(props[k]) for k in props if k.lower() in NAME_KEYS and props[k]), None)
            if nm is None:
                nm = next((str(v) for v in props.values() if isinstance(v, str)), f"Wilayah {i + 1}")
            pts = np.array(list(_flat(f["geometry"]["coordinates"])), float)
            names.append(nm)
            cents.append(pts[:, :2].mean(0))
        return gj, names, np.array(cents)
    except Exception:
        return None


def station_period_pni(annual, y0, y1, sel, coords):
    d = annual[(annual["key"] >= y0) & (annual["key"] <= y1) & annual["station"].isin(sel)].dropna(subset=["pni"])
    g = d.groupby("station", as_index=False)["pni"].mean().merge(coords, on="station", how="inner")
    g = g.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    g["kategori"] = pd.cut(g["pni"], bins=PNI_BINS, labels=PNI_LABELS, right=False).astype(str)
    return g


def make_map(g, height=400, geo=None):
    fig = go.Figure()
    if geo is not None:
        gj, names, cents = geo
        sx = g[["lon", "lat"]].to_numpy(float)
        d2 = (cents[:, None, 0] - sx[None, :, 0]) ** 2 + (cents[:, None, 1] - sx[None, :, 1]) ** 2
        cats = g["kategori"].to_numpy()[d2.argmin(1)]
        ids = np.array([str(i) for i in range(len(names))])
        nms = np.array(names)
        for cat in PNI_LABELS:
            m = cats == cat
            if m.any():
                fig.add_trace(go.Choroplethmap(
                    geojson=gj, locations=list(ids[m]), z=[1] * int(m.sum()), featureidkey="properties.__id",
                    colorscale=[[0, CAT_COLORS[cat]], [1, CAT_COLORS[cat]]], showscale=False, marker_opacity=0.72,
                    marker_line_width=0.6, marker_line_color="white", text=list(nms[m]),
                    hovertemplate="%{text}<extra></extra>", showlegend=False))
    # halo putih supaya titik menonjol di atas peta
    fig.add_trace(go.Scattermap(lat=g["lat"], lon=g["lon"], mode="markers", hoverinfo="skip",
                                marker=dict(size=34, color="white", opacity=0.95), showlegend=False))
    for cat in PNI_LABELS:
        s = g[g["kategori"] == cat]
        if len(s):
            fig.add_trace(go.Scattermap(
                lat=s["lat"], lon=s["lon"], mode="markers+text", text=s["station"], textposition="top right",
                textfont=dict(size=12, color="#3E2400"), marker=dict(size=25, color=CAT_COLORS[cat]),
                name=cat, customdata=s["pni"],
                hovertemplate="<b>%{text}</b><br>PNI: %{customdata:.1f}%<extra></extra>"))
    span = max(float(g["lat"].max() - g["lat"].min()), float(g["lon"].max() - g["lon"].min()))
    zoom = float(np.clip(5 + np.log2(8 / (span + 0.3)), 5, 9))
    fig.update_layout(
        map=dict(style="carto-positron",
                 center=dict(lat=float((g["lat"].max() + g["lat"].min()) / 2),
                             lon=float((g["lon"].max() + g["lon"].min()) / 2)), zoom=zoom),
        margin=dict(l=0, r=0, t=0, b=0), height=height, paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=0.01, x=0.01, bgcolor="rgba(255,255,255,.9)", font=dict(size=11)))
    return fig


def build_insights(episodes, dryspell, rank_run, ext):
    items = []
    if len(episodes):
        e = episodes.iloc[0]
        items.append(f"Episode RUN dengan defisit terbesar ada di **{e.station}**, {e.mulai} sampai {e.selesai}; "
                     f"durasi {int(e.L_bulan)} bulan, defisit {e.D_mm:.1f} mm.")
    if len(dryspell):
        r = dryspell.sort_values("hari", ascending=False).iloc[0]
        items.append(f"Dry spell terpanjang di **{r.station}**: {int(r.hari)} hari "
                     f"({r.mulai:%d %b %Y} - {r.selesai:%d %b %Y}); hari kering = CH < {WET_DAY_MM} mm.")
    if len(rank_run):
        r = rank_run.iloc[0]
        items.append(f"Episode RUN terbanyak: **{r.station}** ({int(r.jumlah_episode)} episode). "
                     "Ini indikator frekuensi, bukan otomatis risiko bencana tertinggi.")
    items.append(f"Audit data: **{int(ext['curiga'].sum())}** hari ekstrem (>= {EXTREME_MM} mm) ditandai untuk diperiksa.")
    items.append("PNI pada bulan dengan normal hujan rendah harus dibaca hati-hati.")
    items.append("Nilai 0 mm dipertahankan sebagai nol hujan valid. Tanggal tak tercatat atau bulan dengan "
                 "kelengkapan di bawah ambang diperlakukan sebagai missing.")
    lis = "".join("<li>" + re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(t)) + "</li>" for t in items)
    return f'<ul class="ins">{lis}</ul>'


def metodologi_md(run_pct, kategori_basis):
    return f"""
- Sumber curah hujan: kolom **curah_hujan_bersih**; kolom `rain` tidak dipakai.
- Nilai 0 mm dipertahankan sebagai nol hujan valid (sesuai keterangan pemilik data).
- Tanggal yang tidak tersedia tidak diubah jadi nol. Bulan dengan kelengkapan harian < {int(MIN_DAYS_FRAC * 100)}% tidak dipakai.
- Normal klimatologis: {NORMAL_START}-{NORMAL_END} (WMO), minimal {MIN_YEARS_NORMAL} tahun valid.
- Kategori PNI memakai basis **{kategori_basis}** (andal = normal >= {MIN_NORMAL_MM} mm).
- Model RUN: threshold persentil ke-{run_pct} per bulan kalender, episode minimal {MIN_RUN} bulan berturut-turut.
- Hari kering pada dry spell: CH < {WET_DAY_MM} mm/hari.
- Hasil mewakili stasiun pengamatan, bukan seluruh wilayah administrasi Jawa Timur.
- Analisis ini mengukur bahaya meteorologis, bukan risiko bencana lengkap (perlu data paparan & kerentanan).
"""
st.markdown(CSS, unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def bg_css():
    """Latar belakang gambar (assets/bg_kekeringan.jpg) dengan lapisan krem agar kartu tetap terbaca."""
    p = ASSETS / "bg_kekeringan.jpg"
    if not p.exists():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode()
    return ("<style>.stApp{background-image:linear-gradient(rgba(255,247,226,.80),rgba(255,226,160,.74)),"
            "url(data:image/jpeg;base64," + b64 + ");background-size:cover;background-position:center;"
            "background-attachment:fixed;}</style>")


@st.cache_data(show_spinner=False)
def sidebar_bg_css():
    """Latar sidebar dari assets/bg_sidebar.jpg, diberi lapisan oranye supaya teks putih tetap terbaca."""
    p = ASSETS / "bg_sidebar.jpg"
    if not p.exists():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode()
    return ("<style>section[data-testid='stSidebar']{"
            "background-image:linear-gradient(180deg,rgba(255,182,46,.55) 0%,rgba(255,154,31,.40) 50%,"
            "rgba(240,127,12,.60) 100%),url(data:image/jpeg;base64," + b64 + ") !important;"
            "background-size:cover !important;background-position:center top !important;"
            "background-repeat:no-repeat !important;}</style>")

    st.subheader("🎯 Jawaban Rumusan Masalah & Insight")
    st.info(
        "**Rumusan masalah:** BMKG dan pengguna iklim di Jawa Timur (pertanian, pengelola air, BPBD) belum punya "
        "gambaran terukur tentang **di mana, kapan, seberapa sering, dan seberapa parah** kekeringan meteorologis "
        "terjadi, serta **apakah kondisinya memburuk** dari waktu ke waktu. Tanpa itu, kewaspadaan dini, jadwal tanam, "
        "dan alokasi air bergantung pada intuisi.")
    st.caption("Semua jawaban dihitung otomatis dan ikut berubah saat persentil RUN, basis PNI, atau data diganti.")

    # ---------- P1: stasiun paling rawan ----------
    st.markdown("#### 1. Di mana: stasiun mana yang paling rawan kekeringan?")
    t = pd.DataFrame({
        "Bulan kering PNI<80 (%)": ok.groupby("station")["pni_kat"].apply(lambda s: (s < 80).mean() * 100),
        "Kering berat PNI<55 (%)": ok.groupby("station")["pni_kat"].apply(lambda s: (s < 55).mean() * 100)})
    rr = rank_run.set_index("station") if len(rank_run) else pd.DataFrame()
    t["Jumlah episode RUN"] = (rr["jumlah_episode"].reindex(t.index).fillna(0).astype(int)
                               if len(rr) else 0)
    t["Dry spell maks (hari)"] = dryspell.groupby("station")["hari"].max().reindex(t.index)
    t["Skor rawan (1 = paling rawan)"] = (t[["Bulan kering PNI<80 (%)", "Jumlah episode RUN",
                                             "Dry spell maks (hari)"]]
                                          .rank(ascending=False).mean(axis=1).round(2))
    t = t.sort_values("Skor rawan (1 = paling rawan)")
    c1, c2 = st.columns([2, 3], gap="medium")
    f1 = px.bar(t.reset_index(), x="station", y="Bulan kering PNI<80 (%)", color="Jumlah episode RUN",
                color_continuous_scale=warm, labels={"station": ""})
    f1.update_layout(height=320, margin=dict(t=10, b=10))
    c1.plotly_chart(f1, theme=None, use_container_width=True, config={"displayModeBar": False})
    c2.dataframe(t.round(1), use_container_width=True)
    a1 = (f"Stasiun paling rawan secara gabungan (proporsi bulan kering, jumlah episode RUN, dry spell terpanjang) "
          f"adalah **{t.index[0]}**, disusul **{t.index[1]}**. Paling sedikit mengalami kekeringan: **{t.index[-1]}**.")
    st.success(a1)
    jawab.append(a1)
    st.caption("Skor rawan = rata-rata peringkat dari tiga indikator; ini ringkasan frekuensi, bukan risiko bencana.")

    # ---------- P2: kapan ----------
    st.markdown("#### 2. Kapan: pada bulan apa kekeringan paling rawan?")
    bm = ok.groupby("month")["pni_kat"].apply(lambda s: (s < 80).mean() * 100).reindex(range(1, 13))
    f2 = px.bar(x=BULAN, y=bm.values, color=bm.values, color_continuous_scale=warm,
                labels={"x": "", "y": "% kejadian bulan kering"})
    f2.update_layout(height=280, margin=dict(t=10, b=10), coloraxis_showscale=False)
    st.plotly_chart(f2, theme=None, use_container_width=True, config={"displayModeBar": False})
    top3 = bm.sort_values(ascending=False).head(3).index
    lg = dryspell[dryspell["hari"] >= 30]
    mlong = BULAN[int(lg["mulai"].dt.month.mode().iloc[0]) - 1] if len(lg) else "-"
    a2 = (f"Bulan yang paling sering berstatus kering: **{', '.join(BULAN[m - 1] for m in top3)}**. "
          f"Dry spell ≥ 30 hari paling sering dimulai pada bulan **{mlong}**.")
    try:
        orr, mo, _, _, sm = logistic_analysis(daily)
        lo, hi = mo.loc[mo["OR"].idxmin(), "bulan"], mo.loc[mo["OR"].idxmax(), "bulan"]
        a2 += (f" Regresi logistik: peluang hari hujan terendah pada **{lo}** dan tertinggi pada **{hi}** "
               f"(AUC data uji {sm['auc']:.2f}).")
    except Exception:
        pass
    st.success(a2)
    jawab.append(a2)

    # ---------- P3: seberapa parah & lama ----------
    st.markdown("#### 3. Seberapa parah dan lama: berapa durasi dan defisit kekeringan?")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total episode RUN", f"{len(episodes):,}")
    c2.metric("Durasi episode terpanjang", f"{int(episodes['L_bulan'].max())} bulan" if len(episodes) else "-")
    c3.metric("Dry spell terpanjang", f"{int(dryspell['hari'].max())} hari" if len(dryspell) else "-")
    if len(episodes):
        e0 = episodes.iloc[0]
        d0 = dryspell.sort_values("hari", ascending=False).iloc[0]
        a3 = (f"Episode paling parah: **{e0.station}**, {e0.mulai} s.d. {e0.selesai} ({int(e0.L_bulan)} bulan, "
              f"defisit {e0.D_mm:.0f} mm, intensitas {e0.I_mm_per_bulan:.0f} mm/bulan). Hari kering berturut-turut "
              f"terpanjang: **{d0.station}**, {int(d0.hari)} hari ({d0.mulai:%b %Y} s.d. {d0.selesai:%b %Y}).")
        st.success(a3)
        jawab.append(a3)
        x1, x2 = st.columns(2, gap="medium")
        x1.write("**5 episode RUN terparah**")
        x1.dataframe(episodes.head(5).assign(mulai=lambda d: d["mulai"].astype(str),
                                             selesai=lambda d: d["selesai"].astype(str)),
                     use_container_width=True, hide_index=True)
        x2.write("**5 dry spell terpanjang**")
        x2.dataframe(dryspell.sort_values("hari", ascending=False).head(5), use_container_width=True, hide_index=True)
    else:
        st.info("Tidak ada episode RUN pada pengaturan ini (naikkan persentil di sidebar).")

    # ---------- P4: makin buruk? ----------
    st.markdown("#### 4. Apakah makin buruk: adakah tren perubahan curah hujan atau dry spell?")
    tr = trend_analysis(annual, annual_cdd)
    if len(tr):
        sig5 = tr[tr["signifikan_5pct"]]
        sigb = tr[tr["signifikan_bonferroni"]]
        a4 = (f"Dari {len(tr)} uji tren, **{len(sig5)}** signifikan pada 5% (tanpa koreksi) dan **{len(sigb)}** "
              "tetap signifikan setelah koreksi Bonferroni.")
        if len(sigb):
            a4 += " Yang kuat: " + ", ".join(
                f"{x.station} ({x.variabel}, {x.sen_slope_per_tahun:+.1f}/tahun)" for x in sigb.itertuples()) + "."
        else:
            a4 += " Belum ada bukti tren yang kuat bahwa kekeringan memburuk secara sistematis."
        st.success(a4)
        jawab.append(a4)
        st.dataframe(tr, use_container_width=True, hide_index=True)
    else:
        st.info("Data belum cukup untuk uji tren (minimal 10 tahun per stasiun).")

    # ---------- P5: bisa dipercaya? ----------
    st.markdown("#### 5. Keandalan: apakah temuan ini bisa dipercaya?")
    n_susp = int(ext["curiga"].sum())
    try:
        sens, ep_a, ep_b, n_same, n_same_d = sensitivity_analysis(daily, run_pct)
        tahan = sens[sens["status"].str.startswith("tahan")].index.tolist() if len(sens) else []
        c1, c2, c3 = st.columns(3)
        c1.metric("Hari ekstrem ditandai curiga", n_susp)
        c2.metric("Episode terparah yang sama", f"{n_same} dari 10")
        c3.metric("Tren yang tahan uji", len(tahan))
        a5 = (f"Sebanyak **{n_susp}** hari ekstrem diaudit. Saat hari curiga dikosongkan, **{n_same} dari 10** episode "
              f"RUN terparah tetap sama, sehingga peringkat kekeringan relatif stabil. "
              + (f"Tren yang tahan di tiga skenario: **{', '.join(tahan)}**." if tahan
                 else "Tidak ada tren yang signifikan di ketiga skenario, jadi klaim tren perlu hati-hati."))
        st.success(a5)
        jawab.append(a5)
        if len(sens):
            st.dataframe(sens, use_container_width=True)
    except Exception as ex:
        st.info(f"Uji ketahanan tidak tersedia: {ex}")

    # ---------- Kesimpulan ----------
    st.markdown("#### 💡 Kesimpulan & implikasi untuk pemangku kepentingan")
    imp = []
    imp.append(f"**Prioritas pemantauan:** {t.index[0]} dan {t.index[1]}.")
    imp.append(f"**Waktu kewaspadaan:** menjelang dan selama **{', '.join(BULAN[m - 1] for m in sorted(top3))}**; "
               "gunakan dry spell > 30 hari sebagai penanda awal dan > 60 hari sebagai status siaga.")
    imp.append("**Pemanfaatan:** jadwal tanam, manajemen waduk dan air baku, serta peringatan dini BPBD dapat "
               "mengacu pada bulan rawan dan ambang dry spell di atas.")
    imp.append("**Batasan:** hanya 7 stasiun dan hanya mengukur **bahaya** meteorologis, bukan risiko bencana "
               "(butuh data paparan dan kerentanan).")
    st.markdown("\n".join(f"- {x}" for x in imp))
    st.write("DEBUG: selesai")

st.markdown(bg_css(), unsafe_allow_html=True)
st.markdown(sidebar_bg_css(), unsafe_allow_html=True)

# ==================================================================
# SIDEBAR
# ==================================================================
logo_upn, logo_sd, logo_bmkg = img_b64("logo_upn.png"), img_b64("logo_sains_data.png"), img_b64("logo_bmkg.png")
PAGES = {"dash": "🏠 Dashboard", "peta": "🗺️ Peta Sebaran", "tentang": "ℹ️ Tentang"}
if "page" not in st.session_state:
    st.session_state["page"] = "dash"

with st.sidebar:
    bm = f'<img src="{logo_bmkg}">' if logo_bmkg else "<span>BMKG</span>"
    st.markdown(f'<div class="sb-logo">{bm}</div><div class="sb-title">Kekeringan<br>Meteorologis</div>'
                '<div class="sb-sub">Stasiun Pengamatan<br>Jawa Timur</div>', unsafe_allow_html=True)
    for _k, _lab in PAGES.items():
        if st.button(_lab, key=f"nav_{_k}", use_container_width=True,
                     type="primary" if st.session_state["page"] == _k else "secondary"):
            st.session_state["page"] = _k
            st.rerun()
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    ctrl = st.expander("⚙️ Pengaturan analisis", expanded=not os.path.exists(DEFAULT_FILE))
    st.markdown(
        '<div style="margin-top:26px;padding:12px 14px;border-radius:14px;background:rgba(255,255,255,.18);'
        'color:#fff;font-size:11.5px;line-height:1.55;text-align:center;">'
        '<b>By Nadia Raissa Romadhoni / 24083010031</b><br>'
        'Proyek utama mata kuliah Konversi, Data Storytelling, '
        'dan Statistika Iklim dan Kebencanaan'
        '</div>', unsafe_allow_html=True)
PAGE = st.session_state["page"]

uploaded = ctrl.file_uploader("Upload data (.xlsx, satu sheet per stasiun)", type=["xlsx"])
run_pct = ctrl.slider("Threshold Model RUN (persentil)", 10, 40, 25, step=5,
                      help="Bulan dianggap defisit bila curah hujan < persentil ini (basis 1991-2020).")
kategori_basis = ctrl.radio("Basis kategori PNI", ["andal", "semua"],
                            help="andal = hanya bulan dengan normal >= 50 mm")

if uploaded is not None:
    file_bytes = uploaded.getvalue()
elif os.path.exists(DEFAULT_FILE):
    with open(DEFAULT_FILE, "rb") as f:
        file_bytes = f.read()
else:
    st.title("Kekeringan Meteorologis Jawa Timur Berdasarkan Stasiun Pengamatan")
    st.info(f"Belum ada data. Buka **Pengaturan analisis** di sidebar lalu upload file Excel, "
            f"atau letakkan `{DEFAULT_FILE}` di folder yang sama dengan `app.py`.")
    st.stop()

try:
    daily, coords, suspect, qa, zero_pivot, ext, meta = load_data(file_bytes)
except Exception as e:
    st.error(f"Gagal membaca data: {e}")
    st.stop()

monl, nm, annual, wet, dry, episodes, rank_run, dryspell, annual_cdd = core_analysis(daily, run_pct, kategori_basis)
stations = sorted(daily["station"].unique())

sel_stations = ctrl.multiselect("Filter stasiun (untuk grafik)", stations, default=stations)
if not sel_stations:
    sel_stations = stations

year_min, year_max = int(daily["date"].dt.year.min()), int(daily["date"].dt.year.max())
ann_ok = annual.dropna(subset=["total"])
ya_min, ya_max = (int(ann_ok["key"].min()), int(ann_ok["key"].max())) if len(ann_ok) else (year_min, year_max)
period = (max(ya_min, ya_max - 4), ya_max)

# ==================================================================
# HEADER (tampil di semua halaman)
# ==================================================================
h1, h2, h3 = st.columns([4.2, 4.0, 1.9], gap="medium", vertical_alignment="center")
with h1:
    st.markdown(
        f'<div class="hdr"><div class="hdr-ic">⛅</div><div><div class="hdr-t">Kekeringan Meteorologis Jawa Timur<br>Berdasarkan Stasiun Pengamatan BMKG</div>'
        f'<div class="hdr-s">Analisis curah hujan {year_min}-{year_max} | {len(stations)} stasiun, PNI, Model RUN, '
        f'regresi logistik, tren, dan korespondensi</div></div></div>', unsafe_allow_html=True)
with h2:
    li_upn = f'<img src="{logo_upn}">' if logo_upn else ""
    li_sd = f'<img src="{logo_sd}">' if logo_sd else ""
    st.markdown(
        '<div class="logos">'
        f'<div class="lg-item">{li_upn}<span>UPN VETERAN<br>JAWA TIMUR</span></div>'
        '<div class="sep"></div>'
        f'<div class="lg-item">{li_sd}<span>PROGRAM STUDI<br>SAINS DATA</span></div>'
        '</div>', unsafe_allow_html=True)
with h3:
    if PAGE == "dash" and ya_min < ya_max:
        with st.container(key="card_period"):
            period = st.slider("📅 Periode tampilan", ya_min, ya_max, period, help="Berlaku untuk peta dan grafik tab Ringkasan.")

st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
p0, p1 = int(period[0]), int(period[1])

k1, k2, k3, k4 = st.columns(4, gap="medium")
k1.markdown(kpi_card("🌡️", "Stasiun pengamatan", len(stations)), unsafe_allow_html=True)
k2.markdown(kpi_card("📅", "Periode data", f"{year_min}-{year_max}"), unsafe_allow_html=True)
k3.markdown(kpi_card("▶️", "Episode RUN", f"{len(episodes):,}"), unsafe_allow_html=True)
k4.markdown(kpi_card("📊", "Observasi harian terisi", f"{daily['ch_mm'].notna().mean() * 100:.1f}%"), unsafe_allow_html=True)
st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

geo = load_geojson()

# ==================================================================
# HALAMAN: DASHBOARD
# ==================================================================
if PAGE == "dash":
    tabs =     _t = st.tabs(["📌 Ringkasan", "🎯 Jawaban & Insight", "🧹 Kualitas Data", "📅 PNI & Peta",
                  "🏜️ Episode RUN & Dry Spell", "📈 Regresi Logistik", "🧭 Korespondensi & Klaster",
                  "📉 Tren & Ketahanan", "📝 Metodologi"])
    # urutan tampilan diubah, tapi indeks lama tabs[0]..tabs[7] tetap berlaku
    tabs = [_t[0], _t[2], _t[3], _t[4], _t[5], _t[6], _t[7], _t[8], _t[1]]
    # ---------------- Tab 1: Ringkasan (tata letak seperti desain) ----------------
    with tabs[0]:
        c1, c2 = st.columns([5, 7], gap="medium")
        with c1:
            with st.container(key="card_temuan"):
                st.markdown(card_title("📍", "Temuan utama"), unsafe_allow_html=True)
                st.markdown(build_insights(episodes, dryspell, rank_run, ext), unsafe_allow_html=True)
        with c2:
            with st.container(key="card_peta"):
                st.markdown(card_title("🗺️", "Peta Sebaran Kondisi Kekeringan Jawa Timur"), unsafe_allow_html=True)
                gp = station_period_pni(annual, p0, p1, sel_stations, coords)
                if len(gp):
                    st.plotly_chart(make_map(gp, height=380, geo=geo), theme=None, use_container_width=True,
                                    config={"displayModeBar": False})
                    st.caption(f"Warna titik = kategori rata-rata PNI tahunan {p0}-{p1}. "
                               + ("Warna wilayah mengikuti stasiun terdekat (estimasi sederhana)." if geo else ""))
                else:
                    st.info("Belum ada PNI tahunan lengkap pada periode ini atau koordinat stasiun tidak tersedia.")

        d1, d2 = st.columns(2, gap="medium")
        with d1:
            with st.container(key="card_bar"):
                st.markdown(card_title("📊", "Total Curah Hujan Tahunan per Stasiun"), unsafe_allow_html=True)
                bar = (annual[(annual["key"] >= p0) & (annual["key"] <= p1) & annual["station"].isin(sel_stations)]
                       .dropna(subset=["total"]).groupby("station", as_index=False)["total"].mean().sort_values("station"))
                if len(bar):
                    fb = px.bar(bar, x="station", y="total", labels={"station": "", "total": "mm per tahun"})
                    fb.update_traces(marker_color="#FFA000")
                    fb.update_layout(height=290, margin=dict(l=62, r=10, t=8, b=34))
                    fb.update_yaxes(automargin=True, title_standoff=8)
                    st.plotly_chart(fb, theme=None, use_container_width=True, config={"displayModeBar": False})
                    st.caption(f"Rata-rata total tahunan {p0}-{p1}.")
                else:
                    st.info("Tidak ada data tahunan lengkap pada periode ini.")
        with d2:
            with st.container(key="card_line"):
                st.markdown(card_title("📈", "Rata-rata PNI Musim Hujan vs Kemarau"), unsafe_allow_html=True)
                sea = []
                for lab, fr in [("Musim Hujan", wet), ("Musim Kemarau", dry)]:
                    t = (fr[(fr["key"] >= p0) & (fr["key"] <= p1) & fr["station"].isin(sel_stations)]
                         .groupby("key", as_index=False)["pni"].mean())
                    t["musim"] = lab
                    sea.append(t)
                sea = pd.concat(sea, ignore_index=True)
                if len(sea):
                    fl = px.line(sea, x="key", y="pni", color="musim", markers=True,
                                 color_discrete_map={"Musim Hujan": "#FBC02D", "Musim Kemarau": "#EF6C00"},
                                 labels={"key": "", "pni": "PNI (%)", "musim": ""})
                    fl.add_hline(y=100, line_dash="dot", line_color="#8D6E63")
                    fl.update_xaxes(dtick=1)
                    fl.update_yaxes(automargin=True, title_standoff=8)
                    fl.update_layout(height=290, margin=dict(l=62, r=10, t=8, b=34),
                                     legend=dict(orientation="h", y=1.14, x=1, xanchor="right"))
                    st.plotly_chart(fl, theme=None, use_container_width=True, config={"displayModeBar": False})
                    st.caption("PNI = curah hujan aktual / normal 1991-2020 x 100.")
                else:
                    st.info("Tidak ada data musiman pada periode ini.")

    # ---------------- Tab 2-7: isi lama, dibungkus kartu ----------------
    with tabs[1]:
        with st.container(key="card_tab1"):
            st.subheader("Ringkasan kualitas data")
            st.dataframe(qa, use_container_width=True)

            fig_zero = px.imshow(zero_pivot, text_auto=".0f", color_continuous_scale="YlOrBr", aspect="auto",
                                 labels=dict(color="% hari tanpa hujan"),
                                 title="Persentase hari tanpa hujan (CH = 0) per bulan")
            st.plotly_chart(fig_zero, use_container_width=True)

            st.subheader("Blok nol panjang di musim hujan (audit)")
            st.caption("Dipertahankan sebagai nol valid sesuai konfirmasi pemilik data; hanya untuk interpretasi.")
            if len(suspect):
                st.dataframe(suspect, use_container_width=True)
            else:
                st.write("Tidak ada.")

            st.subheader(f"Hari ekstrem (>= {EXTREME_MM} mm)")
            c1, c2, c3 = st.columns(3)
            c1.metric("Total hari ekstrem", len(ext))
            c2.metric("Ditandai curiga", int(ext["curiga"].sum()))
            c3.metric("Berdiri sendiri / berulang", f"{int(ext['sendirian'].sum())} / {int(ext['berulang'].sum())}")
            only_susp = st.checkbox("Tampilkan hanya yang curiga", value=False)
            show = ext[ext["curiga"]] if only_susp else ext
            st.dataframe(show.drop(columns=["n_nilai_sama"]), use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: PNI & PETA
    # ------------------------------------------------------------------
    with tabs[2]:
        with st.container(key="card_tab2"):
            st.subheader("Kalender PNI bulanan")
            st_pick = st.selectbox("Pilih stasiun", stations)
            one = monl[monl.station == st_pick]
            pv = one.pivot(index="year", columns="month", values="pni_ok").reindex(columns=range(1, 13))
            nrm = one.pivot(index="year", columns="month", values="normal").reindex(index=pv.index, columns=range(1, 13))
            low = one.pivot(index="year", columns="month", values="normal_rendah").reindex(index=pv.index, columns=range(1, 13))
            custom = np.empty(nrm.shape, dtype=object)
            for r in range(nrm.shape[0]):
                for c in range(12):
                    v = nrm.iat[r, c]
                    if pd.isna(v):
                        custom[r, c] = "Normal/data tidak tersedia"
                    else:
                        custom[r, c] = f"Normal: {v:.1f} mm<br>" + (
                            "Normal rendah: interpretasi hati-hati" if bool(low.iat[r, c]) else "Normal memadai")
                        PNI_SCALE = [[0, "#C62828"], [.275, "#C62828"], [.275, "#EF6C00"], [.35, "#EF6C00"],
                         [.35, "#F9A825"], [.425, "#F9A825"], [.425, "#DCE775"], [.5, "#DCE775"],
                         [.5, "#81C784"], [.75, "#81C784"], [.75, "#2E7D32"], [1, "#2E7D32"]]
            fig_hm = go.Figure(go.Heatmap(
                z=pv.values, x=BULAN, y=pv.index.astype(str), customdata=custom, colorscale=PNI_SCALE,
                zmin=0, zmax=200, xgap=1, ygap=1,
                colorbar=dict(
                    title="PNI (%)",
                    tickvals=[0, 40, 55, 80, 110, 150, 200],
                    ticktext=["0", "40", "55", "80", "110", "150", "200+"]
                ),
                hovertemplate="Tahun %{y} | %{x}<br>PNI: %{z:.1f}%<br>%{customdata}<extra></extra>"))
            fig_hm.update_layout(title=f"Kalender PNI bulanan - {st_pick}", height=700,
                                 yaxis=dict(autorange="reversed", dtick=1))
            st.plotly_chart(fig_hm, use_container_width=True)
            st.caption("PNI = curah hujan aktual / normal x 100. Sel kosong = normal atau data tidak tersedia, bukan nol. "
                       "Warna dibatasi pada rentang 0-200%, sehingga PNI di atas 200% (terutama pada bulan bernormal rendah) "
                       "tampil dengan warna yang sama.")

            st.subheader("Peta PNI tahunan")
            yrs_map = sorted(int(y) for y in annual.dropna(subset=["pni"])["key"].unique())
            if yrs_map:
                yr_pick = st.select_slider("Pilih tahun", options=yrs_map, value=yrs_map[-1], key="yr_tab3")
                gy3 = station_period_pni(annual, yr_pick, yr_pick, sel_stations, coords)
                if len(gy3):
                    cm, ct = st.columns([7, 3], gap="medium")
                    cm.plotly_chart(make_map(gy3, height=560, geo=geo), theme=None, use_container_width=True,
                                    config={"displayModeBar": False})
                    tb = gy3[["station", "pni", "kategori"]].rename(
                        columns={"station": "Stasiun", "pni": "PNI (%)", "kategori": "Kategori"})
                    tb["PNI (%)"] = tb["PNI (%)"].round(1)
                    ct.dataframe(tb.sort_values("PNI (%)"), use_container_width=True, hide_index=True)
                else:
                    st.info("Tidak ada PNI tahunan untuk tahun ini.")
            else:
                st.warning("Koordinat (lat/lon) atau PNI tahunan tidak tersedia untuk membuat peta.")

            st.subheader("Normal curah hujan bulanan (1991-2020)")
            st.dataframe(nm.pivot(index="station", columns="month", values="normal").round(0)
                         .rename(columns=dict(zip(range(1, 13), BULAN))), use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 4: EPISODE RUN & DRY SPELL
    # ------------------------------------------------------------------
    with tabs[3]:
        with st.container(key="card_tab3"):
            st.subheader("Episode kekeringan (Model RUN)")
            ep_sel = episodes[episodes["station"].isin(sel_stations)]
            if len(ep_sel):
                top_n = st.slider("Tampilkan N episode terparah", 10, 100, 60, step=10)
                et = ep_sel.head(top_n).copy()
                et["start"] = et["mulai"].dt.to_timestamp()
                et["end"] = et["selesai"].dt.to_timestamp(how="end")
                et["mid"] = et["start"] + (et["end"] - et["start"]) / 2
                et["periode"] = et["mulai"].astype(str) + " s.d. " + et["selesai"].astype(str)
                fig_tl = px.scatter(
                    et, x="mid", y="station", size="D_mm", color="L_bulan", size_max=34,
                    color_continuous_scale=[[0, "#FFE082"], [0.5, "#FFA000"], [1, "#B71C1C"]],
                    custom_data=["periode", "L_bulan", "D_mm", "I_mm_per_bulan"],
                    labels={"mid": "", "station": "", "L_bulan": "Durasi (bulan)"}, height=480)
                fig_tl.update_traces(
                    marker=dict(line=dict(color="white", width=1), opacity=0.9),
                    hovertemplate="<b>%{y}</b><br>%{customdata[0]}<br>Durasi: %{customdata[1]} bulan"
                                "<br>Defisit: %{customdata[2]:.0f} mm<br>Intensitas: %{customdata[3]:.0f} mm/bulan<extra></extra>")
                for r in et.nlargest(3, "D_mm").itertuples():
                    fig_tl.add_annotation(x=str(r.mid), y=r.station, text=f"{r.D_mm:.0f} mm",
                                        showarrow=True, arrowhead=0, ax=0, ay=-38, font=dict(size=11))
                fig_tl.update_xaxes(showgrid=True, gridcolor="rgba(120,80,0,.12)")
                fig_tl.update_yaxes(showgrid=True, gridcolor="rgba(120,80,0,.08)")
                st.plotly_chart(fig_tl, use_container_width=True)
                st.caption("Setiap lingkaran = satu episode RUN. Ukuran = defisit total (mm), warna = durasi (bulan). "
                        "Arahkan kursor untuk rincian.")

                st.write("**Peringkat stasiun berdasarkan jumlah episode RUN**")
                rr = rank_run[rank_run["station"].isin(sel_stations)]
                fig_rank = px.bar(rr, x="station", y="jumlah_episode", color="durasi_maks_bulan",
                                    color_continuous_scale=["#FFE082", "#FFA000", "#E65100"],
                                    hover_data=["durasi_maks_bulan", "defisit_maks_mm", "intensitas_rata2"],
                                    title="Peringkat stasiun berdasarkan jumlah episode RUN",
                                    labels={"station": "Stasiun", "jumlah_episode": "Jumlah episode",
                                            "durasi_maks_bulan": "Durasi maks (bulan)"})
                st.plotly_chart(fig_rank, use_container_width=True)
                st.dataframe(ep_sel.assign(mulai=ep_sel["mulai"].astype(str), selesai=ep_sel["selesai"].astype(str)),
                                use_container_width=True)
            else:
                st.info("Tidak ada episode (naikkan persentil RUN di sidebar).")

            st.subheader("Dry spell (hari kering berturut-turut) per tahun")
            dryspell_explorer(daily, episodes, stations)
            cdd = annual_cdd[[c for c in annual_cdd.columns if c in sel_stations]]
            fig_cdd = px.line(cdd, labels={"value": "Hari kering berturut-turut terpanjang", "tahun": "Tahun",
                                           "station": "Stasiun"}, title="Dry spell terpanjang per tahun")
            st.plotly_chart(fig_cdd, use_container_width=True)
            st.write("**5 dry spell terpanjang**")
            st.dataframe(dryspell.sort_values("hari", ascending=False).head(5), use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 5: REGRESI LOGISTIK
    # ------------------------------------------------------------------
    with tabs[4]:
        with st.container(key="card_tab4"):
            st.subheader("Regresi logistik peluang hari hujan")
            try:
                orr, mo, fpr, tpr, sm = logistic_analysis(daily)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("AUC (uji > 2015)", f"{sm['auc']:.3f}")
                c2.metric("Akurasi", f"{sm['acc']:.3f}")
                c3.metric("Sensitivitas", f"{sm['sens']:.3f}")
                c4.metric("Spesifisitas", f"{sm['spec']:.3f}")
                st.caption(f"n = {sm['nobs']:,} | referensi: Januari & {sm['ref_st']} | "
                           f"Uji G: chi2={sm['LR']:.1f}, df={sm['df_lr']}, p={sm['p_lr']:.3g} | "
                           f"McFadden R2={sm['r2']:.3f} | Hosmer-Lemeshow p={sm['p_hl']:.3g} "
                           "(n besar -> HL cenderung signifikan; AUC lebih informatif) | "
                           f"cut-off Youden={sm['cutoff']:.3f}")
                c1, c2 = st.columns(2)
                fig_roc = go.Figure()
                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"AUC = {sm['auc']:.3f}",
                                             line=dict(color="#0B4F6C", width=2)))
                fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Acak",
                                             line=dict(dash="dash", color="grey")))
                fig_roc.update_layout(title="Kurva ROC (data uji)", xaxis_title="1 - Spesifisitas",
                                      yaxis_title="Sensitivitas")
                c1.plotly_chart(fig_roc, use_container_width=True)
                fig_or = px.bar(mo, x="bulan", y="OR", log_y=True, color_discrete_sequence=["#1C7293"],
                                title="Odds ratio hari hujan per bulan (ref: Januari)")
                fig_or.add_hline(y=1, line_dash="dash", line_color="red")
                c2.plotly_chart(fig_or, use_container_width=True)
                st.write("**Tabel odds ratio**")
                st.dataframe(orr.round(3), use_container_width=True)
            except Exception as e:
                st.error(f"Regresi logistik gagal dijalankan: {e}")

    # ------------------------------------------------------------------
    # TAB 6: KORESPONDENSI & KLASTER
    # ------------------------------------------------------------------
    with tabs[5]:
        with st.container(key="card_tab5"):
            ok = monl.dropna(subset=["kategori"])
            st.subheader("Analisis korespondensi")
            c1, c2 = st.columns(2)
            try:
                ct_st = pd.crosstab(ok["station"], ok["kategori"])
                ct1, F1, G1, pct1, s1 = run_ca(ct_st)
                c1.plotly_chart(ca_figure(ct1, F1, G1, pct1, "Stasiun x Kategori PNI", "Stasiun"), use_container_width=True)
                c1.caption(f"chi2={s1['chi2']:.1f}, df={s1['dof']}, p={s1['p']:.3g}, Cramer's V={s1['v']:.3f}")
                ok2 = ok.assign(bulan=ok["month"].map(lambda m: BULAN[m - 1]))
                ct_bl = pd.crosstab(ok2["bulan"], ok2["kategori"])
                ct2, F2, G2, pct2, s2 = run_ca(ct_bl)
                c2.plotly_chart(ca_figure(ct2, F2, G2, pct2, "Bulan x Kategori PNI", "Bulan"), use_container_width=True)
                c2.caption(f"chi2={s2['chi2']:.1f}, df={s2['dof']}, p={s2['p']:.3g}, Cramer's V={s2['v']:.3f}")
                st.caption("Observasi bulanan berautokorelasi, uji chi-square dipakai sebagai alat deskriptif.")
                st.write("**Tabel kontingensi stasiun x kategori**")
                st.dataframe(ct_st, use_container_width=True)
            except Exception as e:
                st.error(f"Analisis korespondensi gagal: {e}")

            st.subheader("Klasterisasi stasiun")
            feat, Xs, best_k, best_s, sil = station_clusters(daily, annual, wet, dry, annual_cdd, monl)
            if sil:
                st.caption("Silhouette: " + " | ".join(f"k={k}: {v:.3f}" for k, v in sil.items()) +
                           f" -> k terpilih = {best_k}")
            st.dataframe(feat.round(2), use_container_width=True)
            if len(feat) >= 3:
                fig_dend = ff.create_dendrogram(Xs, labels=feat.index.tolist(),
                                                linkagefun=lambda x: linkage(x, "ward"))
                fig_dend.update_layout(title="Dendrogram stasiun (Ward) - eksploratif", height=450)
                st.plotly_chart(fig_dend, use_container_width=True)
            st.caption("Jumlah stasiun kecil -> klaster dipakai untuk eksplorasi, bukan kesimpulan statistik kuat.")

    # ------------------------------------------------------------------
    # TAB 7: TREN & KETAHANAN
    # ------------------------------------------------------------------
    with tabs[6]:
        with st.container(key="card_tab6"):
            st.subheader("Uji tren Mann-Kendall & Sen's slope")
            trend = trend_analysis(annual, annual_cdd)
            if len(trend):
                st.dataframe(trend, use_container_width=True)
                st.caption("signifikan_5pct = tanpa koreksi; signifikan_bonferroni = setelah koreksi uji berganda.")
            else:
                st.info("Data belum cukup (minimal 10 tahun per stasiun).")

            st.subheader("Uji ketahanan tren")
            st.caption("Empat skenario: data apa adanya | hari ekstrem curiga dikosongkan (B) | tahun 2023-2025 dibuang (C) | gabungan B + C (D).")
            sens, ep_a, ep_b, n_same, n_same_d = sensitivity_analysis(daily, run_pct)
            if len(sens):
                st.dataframe(sens, use_container_width=True)
                tahan = sens[sens["status"].str.startswith("tahan")].index.tolist()
                rapuh = sens[sens["status"].str.startswith(("rapuh", "berubah"))].index.tolist()
                st.markdown(f"- **Tahan:** {', '.join(tahan) if tahan else 'tidak ada'}\n"
                            f"- **Rapuh/berubah:** {', '.join(rapuh) if rapuh else 'tidak ada'}")
            st.markdown(f"**Model RUN:** {len(ep_a)} episode (apa adanya) vs {len(ep_b)} episode (ekstrem curiga "
                        f"dikosongkan); **{n_same} dari 10** episode terparah sama di kedua skenario.")
            c1, c2 = st.columns(2)
            c1.write("5 episode terparah - data apa adanya")
            c1.dataframe(ep_a.head(5), use_container_width=True)
            c2.write("5 episode terparah - ekstrem curiga dikosongkan")
            c2.dataframe(ep_b.head(5), use_container_width=True)

    # ---------------- Tab 8: Metodologi ----------------
    with tabs[7]:
        with st.container(key="card_tab7"):
            st.subheader("Catatan metodologi dan keterbatasan")
            st.warning("PNI adalah indeks relatif terhadap normal klimatologis. Pada bulan dengan normal sangat rendah, "
                       "PNI bisa sangat besar atau berubah tajam. Gunakan curah hujan aktual (mm), PNI musiman/tahunan, "
                       "dan indikator RUN secara bersamaan.")
            st.markdown(metodologi_md(run_pct, kategori_basis))

    with tabs[8]:
        with st.container(key="card_tab8"):
            try:
                render_jawaban(monl, annual, episodes, rank_run, dryspell, annual_cdd, daily, ext, run_pct,
                               fx=dict(trend_analysis=trend_analysis, logistic_analysis=logistic_analysis,
                                       sensitivity_analysis=sensitivity_analysis))
            except Exception as e:
                st.exception(e)

# ==================================================================
# HALAMAN: PETA SEBARAN
# ==================================================================
elif PAGE == "peta":
    with st.container(key="card_pmap"):
        st.markdown(card_title("🗺️", "Peta Sebaran Kondisi Kekeringan per Tahun"), unsafe_allow_html=True)
        years_avail = sorted(int(y) for y in ann_ok["key"].unique())
        if years_avail:
            yr = st.select_slider("Pilih tahun", options=years_avail, value=years_avail[-1])
            gy = station_period_pni(annual, yr, yr, sel_stations, coords)
            if len(gy):
                st.plotly_chart(make_map(gy, height=560, geo=geo), theme=None, use_container_width=True,
                                config={"displayModeBar": False})
                tbl = gy[["station", "pni", "kategori"]].rename(
                    columns={"station": "Stasiun", "pni": "PNI tahunan (%)", "kategori": "Kategori"})
                tbl["PNI tahunan (%)"] = tbl["PNI tahunan (%)"].round(1)
                st.dataframe(tbl.sort_values("PNI tahunan (%)"), use_container_width=True, hide_index=True)
            else:
                st.info("Tidak ada PNI tahunan untuk tahun ini.")
        if geo is None:
            st.caption("Tips: letakkan file batas wilayah Jawa Timur di `assets/jatim.geojson` untuk mewarnai "
                       "kabupaten/kota. Tanpa file itu, peta menampilkan titik stasiun saja.")
        else:
            st.caption("Warna wilayah mengikuti kategori stasiun terdekat (estimasi sederhana, bukan interpolasi).")

# ==================================================================
# HALAMAN: TENTANG
# ==================================================================
else:
    with st.container(key="card_tentang"):
        st.markdown(card_title("ℹ️", "Tentang Dashboard"), unsafe_allow_html=True)
        st.markdown(f"""
**Analisis Kekeringan Meteorologis di Tujuh Stasiun Jawa Timur Periode 1990–2025 Menggunakan Percent of Normal Index dan Model RUN**

Dashboard ini menyajikan hasil analisis curah hujan harian {len(stations)} stasiun pengamatan di Jawa Timur
({year_min}-{year_max}) yang disusun pada kegiatan Magang Mandiri di BMKG Stasiun Meteorologi Kelas I Juanda,
Program Studi Sains Data, UPN "Veteran" Jawa Timur.

**Cara membaca**
- Tab **Ringkasan** memuat temuan utama, peta, dan grafik pada periode yang dipilih di pojok kanan atas.
- Panel **Pengaturan analisis** di sidebar mengubah ambang model RUN, basis kategori PNI, dan filter stasiun.
- PNI di atas 100% berarti curah hujan di atas normal 1991-2020, di bawah 100% berarti di bawah normal.
""")
        st.markdown("**Catatan metodologi**")
        st.markdown(metodologi_md(run_pct, kategori_basis))