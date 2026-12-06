import pandas as pd
import plotly.express as px
import streamlit as st

BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def render_jawaban(monl, annual, episodes, rank_run, dryspell, annual_cdd, daily, ext, run_pct, fx):
    """fx = dict berisi fungsi trend_analysis, logistic_analysis, sensitivity_analysis dari app.py"""
    warm = ["#FFE082", "#FFA000", "#E65100"]
    ok = monl.dropna(subset=["pni_kat"])

    st.subheader("🎯 Jawaban Rumusan Masalah & Insight")
    st.info(
        "**Rumusan masalah:** BMKG dan pengguna iklim di Jawa Timur (pertanian, pengelola air, BPBD) belum punya "
        "gambaran terukur tentang **di mana, kapan, seberapa sering, dan seberapa parah** kekeringan meteorologis "
        "terjadi, serta **apakah kondisinya memburuk** dari waktu ke waktu. Tanpa itu, kewaspadaan dini, jadwal tanam, "
        "dan alokasi air bergantung pada intuisi.")
    st.caption("Semua jawaban dihitung otomatis dan ikut berubah saat persentil RUN, basis PNI, atau data diganti.")

    # ---------- P1 ----------
    st.markdown("#### 1. Di mana: stasiun mana yang paling rawan kekeringan?")
    t = pd.DataFrame({
        "Bulan kering PNI<80 (%)": ok.groupby("station")["pni_kat"].apply(lambda s: (s < 80).mean() * 100),
        "Kering berat PNI<55 (%)": ok.groupby("station")["pni_kat"].apply(lambda s: (s < 55).mean() * 100)})
    if len(rank_run):
        t["Jumlah episode RUN"] = rank_run.set_index("station")["jumlah_episode"].reindex(t.index).fillna(0).astype(int)
    else:
        t["Jumlah episode RUN"] = 0
    t["Dry spell maks (hari)"] = dryspell.groupby("station")["hari"].max().reindex(t.index)
    t["Skor rawan (1 = paling rawan)"] = (t[["Bulan kering PNI<80 (%)", "Jumlah episode RUN", "Dry spell maks (hari)"]]
                                          .rank(ascending=False).mean(axis=1).round(2))
    t = t.sort_values("Skor rawan (1 = paling rawan)")
    c1, c2 = st.columns([2, 3], gap="medium")
    f1 = px.bar(t.reset_index(), x="station", y="Bulan kering PNI<80 (%)", color="Jumlah episode RUN",
                color_continuous_scale=warm, labels={"station": ""})
    f1.update_layout(height=320, margin=dict(t=10, b=10))
    c1.plotly_chart(f1, theme=None, use_container_width=True, config={"displayModeBar": False})
    c2.dataframe(t.round(1), use_container_width=True)
    st.success(f"Stasiun paling rawan secara gabungan (proporsi bulan kering, jumlah episode RUN, dry spell "
               f"terpanjang) adalah **{t.index[0]}**, disusul **{t.index[1]}**. Paling sedikit mengalami "
               f"kekeringan: **{t.index[-1]}**.")
    st.caption("Skor rawan = rata-rata peringkat dari tiga indikator; ini ringkasan frekuensi, bukan risiko bencana.")

    # ---------- P2 ----------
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
        orr, mo, _, _, sm = fx["logistic_analysis"](daily)
        lo, hi = mo.loc[mo["OR"].idxmin(), "bulan"], mo.loc[mo["OR"].idxmax(), "bulan"]
        a2 += (f" Regresi logistik: peluang hari hujan terendah pada **{lo}** dan tertinggi pada **{hi}** "
               f"(AUC data uji {sm['auc']:.2f}).")
    except Exception:
        pass
    st.success(a2)

    # ---------- P3 ----------
    st.markdown("#### 3. Seberapa parah dan lama: berapa durasi dan defisit kekeringan?")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total episode RUN", f"{len(episodes):,}")
    c2.metric("Durasi episode terpanjang", f"{int(episodes['L_bulan'].max())} bulan" if len(episodes) else "-")
    c3.metric("Dry spell terpanjang", f"{int(dryspell['hari'].max())} hari" if len(dryspell) else "-")
    if len(episodes):
        e0 = episodes.iloc[0]
        d0 = dryspell.sort_values("hari", ascending=False).iloc[0]
        st.success(f"Episode paling parah: **{e0.station}**, {e0.mulai} s.d. {e0.selesai} ({int(e0.L_bulan)} bulan, "
                   f"defisit {e0.D_mm:.0f} mm, intensitas {e0.I_mm_per_bulan:.0f} mm/bulan). Hari kering "
                   f"berturut-turut terpanjang: **{d0.station}**, {int(d0.hari)} hari "
                   f"({d0.mulai:%b %Y} s.d. {d0.selesai:%b %Y}).")
        x1, x2 = st.columns(2, gap="medium")
        x1.write("**5 episode RUN terparah**")
        x1.dataframe(episodes.head(5).assign(mulai=lambda d: d["mulai"].astype(str),
                                             selesai=lambda d: d["selesai"].astype(str)),
                     use_container_width=True, hide_index=True)
        x2.write("**5 dry spell terpanjang**")
        x2.dataframe(dryspell.sort_values("hari", ascending=False).head(5),
                     use_container_width=True, hide_index=True)
    else:
        st.info("Tidak ada episode RUN pada pengaturan ini (naikkan persentil di sidebar).")

    # ---------- P4 ----------
    st.markdown("#### 4. Apakah makin buruk: adakah tren perubahan curah hujan atau dry spell?")
    tr = fx["trend_analysis"](annual, annual_cdd)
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
        st.dataframe(tr, use_container_width=True, hide_index=True)
    else:
        st.info("Data belum cukup untuk uji tren (minimal 10 tahun per stasiun).")

    # ---------- P5 ----------
    st.markdown("#### 5. Keandalan: apakah temuan ini bisa dipercaya?")
    n_susp = int(ext["curiga"].sum())
    try:
        sens, ep_a, ep_b, n_same = fx["sensitivity_analysis"](daily, run_pct)
        tahan = sens[sens["status"].str.startswith("tahan")].index.tolist() if len(sens) else []
        c1, c2, c3 = st.columns(3)
        c1.metric("Hari ekstrem ditandai curiga", n_susp)
        c2.metric("Episode terparah yang sama", f"{n_same} dari 10")
        c3.metric("Tren yang tahan uji", len(tahan))
        st.success(f"Sebanyak **{n_susp}** hari ekstrem diaudit. Saat hari curiga dikosongkan, **{n_same} dari 10** "
                   "episode RUN terparah tetap sama, sehingga peringkat kekeringan relatif stabil. "
                   + (f"Tren yang tahan di tiga skenario: **{', '.join(tahan)}**." if tahan
                      else "Tidak ada tren yang signifikan di ketiga skenario, jadi klaim tren perlu hati-hati."))
        if len(sens):
            st.dataframe(sens, use_container_width=True)
    except Exception as ex:
        st.info(f"Uji ketahanan tidak tersedia: {ex}")

    # ---------- Kesimpulan ----------
    st.markdown("#### 💡 Kesimpulan & implikasi untuk pemangku kepentingan")
    imp = [
        f"**Prioritas pemantauan:** {t.index[0]} dan {t.index[1]}.",
        f"**Waktu kewaspadaan:** menjelang dan selama **{', '.join(BULAN[m - 1] for m in sorted(top3))}**; "
        "gunakan dry spell > 30 hari sebagai penanda awal dan > 60 hari sebagai status siaga.",
        "**Pemanfaatan:** jadwal tanam, manajemen waduk dan air baku, serta peringatan dini BPBD dapat "
        "mengacu pada bulan rawan dan ambang dry spell di atas.",
        "**Batasan:** hanya 7 stasiun dan hanya mengukur **bahaya** meteorologis, bukan risiko bencana "
        "(butuh data paparan dan kerentanan).",
    ]
    st.markdown("\n".join(f"- {x}" for x in imp))