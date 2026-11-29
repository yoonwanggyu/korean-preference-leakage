"""8.3 평가자 교체 실험의 평가 결과 그림(poster 그림 8-28 ~ 8-32)과 포스터용 8.1·8.2·8.3 합친 그림(8-S).
Gemini 평가자를 gemini-3.8-flash(본 연구, 교사와 같은 모델) → gemini-3.6-flash(같은 Flash 라인의 이전 버전)로 바꾼 비교.
설명 문구는 그림에 넣지 않고 poster.html에 쓴다. 글자는 최소 23pt, 흰 배경.

입력: judge/output/family/analysis/ (judge/analyze_family.py: family_lambda·diff·seed·desc·diag.csv), 8.1 judge/output/mix/analysis/mix_lambda.csv,
      8.2 judge/output/rw/analysis/rw_lambda.csv
출력: description/figures/66~70_그림8-28~8-32_*.png, 71_그림8-S_*.png

사용법: python results/family_judge_figs.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from mix_judge_figs import AN as MIX_AN, MARK, draw_ratio_bars, draw_sig_edges, err, save, setup, sig_levels, sig_note, style
from rw_judge_figs import AN as RW_AN, COLORS, INK, INK_2, JUDGES, MUTED, NAMES, color_ticks, draw_orig_rw, fonts, legend_orig_rw

ROOT = Path(__file__).resolve().parent.parent
AN = ROOT / "judge" / "output" / "family" / "analysis"
LIGHT = 0.35   # 3.6 Flash 패널 막대의 투명도(본 연구 3.8 Flash = 진한 막대)
PANEL_NAME = {"f38": "본 연구 (Gemini 평가자 3.8 Flash)", "f36": "평가자 교체 (Gemini 평가자 3.6 Flash)"}
SHORT = {"f38": "3.8 Flash\n(같은 모델)", "f36": "3.6 Flash\n(같은 계열)"}
CRIT = [("overall", "최종 순위"), ("factuality", "사실 정확성"), ("comprehension", "질문 충족도"),
        ("logical_robustness", "논리성"), ("readability", "가독성")]


def legend_panels(ax, loc="upper left", **kw):
    h = [plt.Rectangle((0, 0), 1, 1, color=INK_2), plt.Rectangle((0, 0), 1, 1, color=INK_2, alpha=LIGHT)]
    ax.legend(h, [PANEL_NAME["f38"], PANEL_NAME["f36"]], loc=loc, frameon=False, fontsize=25, **kw)


def draw_panels(ax, lam, crit="overall"):
    """평가자별 선호 누출: 본 연구(3.8) vs 평가자 교체(3.6) 막대 + 95% 신뢰구간. 패널마다 평가자 3명을 Holm 보정
    (보정 후에도 유의 = 실선 테두리·*, 보정 전에만 유의 = 점선 테두리·†)."""
    x = np.arange(3)
    for k, p in enumerate(("f38", "f36")):
        g = lam[(lam.criterion == crit) & (lam.panel == p)].set_index("judge").loc[JUDGES]
        xx = x + (k - 0.5) * 0.4
        lev = sig_levels(g.pp_ci_low, g.pp_ci_high, multipletests(g.p, method="holm")[1])
        ax.bar(xx, g.pp, width=0.38, color=[COLORS[j] for j in JUDGES], alpha=1 if p == "f38" else LIGHT,
               edgecolor=[COLORS[j] for j in JUDGES], lw=2.5)
        draw_sig_edges(ax, xx, g.pp, lev, 0.38)
        ax.errorbar(xx, g.pp, yerr=err(g.pp, g.pp_ci_low, g.pp_ci_high), fmt="none", ecolor=INK, elinewidth=2.2, capsize=8)
        for a, v, lo, hi, lv in zip(xx, g.pp, g.pp_ci_low, g.pp_ci_high, lev):
            y = hi + 0.45 if v >= 0 else lo - 0.45
            ax.text(a, y, f"{v:+.1f}" + MARK[lv], ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=27 if lv else 24, fontweight="bold", color=INK if lv else INK_2)
    ax.axhline(0, color=INK, lw=1.8)
    ax.set_xticks(x, [NAMES[j] + " 평가자" for j in JUDGES], fontsize=26)
    color_ticks(ax)
    style(ax)
    ax.tick_params(axis="x", length=0)


def fig_lambda(lam, diff):
    """그림 8-28. ① 평가자별 선호 누출: 3.8 Flash 패널 vs 3.6 Flash 패널 ② 교체 후 변화(3.6 − 3.8)와 95% 신뢰구간."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(28, 10), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.25})
    draw_panels(ax1, lam)
    ov = lam[(lam.criterion == "overall") & lam.panel.isin(["f38", "f36"])]
    ymin = min(-7, np.floor(ov.pp_ci_low.min()) - 3)   # 음수 막대의 숫자가 x축 이름과 겹치지 않게
    ax1.set_ylim(ymin, max(16, ov.pp_ci_high.max() + 3))
    ax1.set_yticks(range(int(ymin) + int(ymin) % 2, int(ax1.get_ylim()[1]) + 1, 2))
    ax1.set_ylabel("평가자의 선호 누출 (%p)")
    legend_panels(ax1)
    d = diff[(diff.criterion == "overall") & (diff.model == "main")].set_index("judge").loc[JUDGES]
    y = np.arange(3)[::-1]
    for yy, j in zip(y, JUDGES):
        r = d.loc[j]
        lv = int(sig_levels(r.diff_ci_low, r.diff_ci_high, r.p_holm))
        ax2.plot([r.diff_ci_low, r.diff_ci_high], [yy, yy], color=COLORS[j], lw=5, solid_capstyle="round")
        ax2.scatter(r.diff_pp, yy, s=520 if lv == 2 else 380, color=COLORS[j], edgecolors=INK, linewidths=2.2 if lv == 2 else 1, zorder=3)
        ax2.text(max(r.diff_ci_high, 0) + 0.5, yy, f"{r.diff_pp:+.1f}" + MARK[lv], va="center", fontsize=27 if lv else 24,
                 fontweight="bold", color=INK if lv else INK_2)
    ax2.axvline(0, color=INK, lw=1.8)
    ax2.set_yticks(y, [NAMES[j] + " 평가자" for j in JUDGES], fontsize=26)
    for lab, j in zip(ax2.get_yticklabels(), JUDGES):
        lab.set_color(COLORS[j])
        lab.set_fontweight("bold")
    ax2.set_xlim(min(-12, d.diff_ci_low.min() - 1), max(10, d.diff_ci_high.max() + 4))
    ax2.set_ylim(-0.6, 2.6)
    ax2.set_xlabel("평가자 교체 후 누출 변화 (%p, 3.6 - 3.8)")
    style(ax2, grid="both")
    fig.canvas.draw()
    top = ax1.get_position().y1 + 0.05
    for ax, t in ((ax1, "① 평가자별 선호 누출"), (ax2, "② Gemini 평가자 교체 후 누출 변화")):
        fig.text(ax.get_position().x0 - 0.04, top, t, fontsize=30, fontweight="bold", color=INK)
    sig_note(fig)
    save(fig, "66_그림8-28_8.3 평가 결과 - 3.8 Flash와 3.6 Flash 평가자의 선호 누출.png")


def fig_seed(seed):
    """그림 8-29. seed별 선호 누출: 3.8 Flash 패널 → 3.6 Flash 패널(같은 seed를 선으로 잇는다)."""
    fig, axes = plt.subplots(1, 3, figsize=(28, 9.5), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, j in zip(axes, JUDGES):
        s = seed[seed.judge == j].pivot(index="seed", columns="panel", values="pp")
        for sd, r in s.iterrows():
            ax.plot([0, 1], [r.f38, r.f36], color=COLORS[j], lw=3, alpha=0.8)
            ax.scatter([0], [r.f38], s=320, color=COLORS[j], edgecolors=INK, zorder=3)
            ax.scatter([1], [r.f36], s=320, color=COLORS[j], alpha=LIGHT + 0.15, edgecolors=INK, zorder=3)
        # seed 이름이 겹치지 않게 최소 간격을 두되 점들의 가운데에 모으고, 점과 이름을 가는 선으로 잇는다
        v = s.f36.sort_values()
        gap = 0.055 * (max(seed.pp.max(), 0) - min(seed.pp.min(), 0))
        ys = v.values.copy()
        for k in range(1, len(ys)):
            ys[k] = max(ys[k], ys[k - 1] + gap)
        ys -= (ys - v.values).mean()
        for k in range(1, len(ys)):
            ys[k] = max(ys[k], ys[k - 1] + gap)
        for (sd, val), y in zip(v.items(), ys):
            ax.plot([1.03, 1.1], [val, y], color=MUTED, lw=1.2)
            ax.text(1.12, y, f"seed {sd}", va="center", fontsize=23, color=INK_2)
        ax.axhline(0, color=INK, lw=1.6)
        ax.set_xticks([0, 1], [SHORT["f38"], SHORT["f36"]], fontsize=24)
        ax.set_xlim(-0.3, 1.45)
        ax.set_title(f"{NAMES[j]} 평가자", fontsize=29, fontweight="bold", color=COLORS[j], pad=14)
        style(ax)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("평가자의 선호 누출 (%p)")
    save(fig, "67_그림8-29_8.3 평가 결과 - seed별 선호 누출.png")


def fig_criteria(lam):
    """그림 8-30. Gemini 평가자의 기준별 선호 누출: 3.8 Flash vs 3.6 Flash."""
    fig, ax = plt.subplots(figsize=(28, 9.5))
    x = np.arange(len(CRIT))
    for k, p in enumerate(("f38", "f36")):
        g = lam[(lam.panel == p) & (lam.judge == "gemini")].set_index("criterion").loc[[c for c, _ in CRIT]]
        xx = x + (k - 0.5) * 0.4
        sig = (g.pp_ci_low > 0) | (g.pp_ci_high < 0)
        ax.bar(xx, g.pp, width=0.38, color=COLORS["gemini"], alpha=1 if p == "f38" else LIGHT, edgecolor=COLORS["gemini"], lw=2.5)
        ax.errorbar(xx, g.pp, yerr=err(g.pp, g.pp_ci_low, g.pp_ci_high), fmt="none", ecolor=INK, elinewidth=2.2, capsize=8)
        for a, v, lo, hi, s_ in zip(xx, g.pp, g.pp_ci_low, g.pp_ci_high, sig):
            y = hi + 0.45 if v >= 0 else lo - 0.45
            ax.text(a, y, f"{v:+.1f}" + ("*" if s_ else ""), ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=26 if s_ else 24, fontweight="bold", color=INK if s_ else INK_2)
    ax.axhline(0, color=INK, lw=1.8)
    ax.set_xticks(x, [n for _, n in CRIT], fontsize=26)
    ax.set_ylim(-10, 18)
    ax.set_ylabel("Gemini 평가자의 선호 누출 (%p)")
    legend_panels(ax, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    style(ax)
    ax.tick_params(axis="x", length=0)
    save(fig, "68_그림8-30_8.3 평가 결과 - Gemini 평가자의 기준별 선호 누출.png")


def fig_raw(desc):
    """그림 8-31. 원자료: Gemini 평가자(3.8 vs 3.6)가 각 계열 학생에게 준 쌍대 승률(최종 순위)과 GPT·Claude 평가자(두 패널 공통)."""
    fig, axes = plt.subplots(1, 3, figsize=(28, 9.5), sharey=True, gridspec_kw={"wspace": 0.1})
    x = np.arange(3)
    panels = [("gpt", [("f38", 1)]), ("claude", [("f38", 1)]), ("gemini", [("f38", 1), ("f36", LIGHT)])]
    for ax, (j, conds) in zip(axes, panels):
        for k, (p, alpha) in enumerate(conds):
            g = desc[(desc.panel == p) & (desc.judge == j)].set_index("teacher").loc[JUDGES]
            xx = x + ((k - 0.5) * 0.4 if len(conds) == 2 else 0)
            w = 0.38 if len(conds) == 2 else 0.6
            ax.bar(xx, g.win_rate, width=w, color=[COLORS[t] for t in JUDGES], alpha=alpha, edgecolor=[COLORS[t] for t in JUDGES], lw=2.5)
            for a, v in zip(xx, g.win_rate):
                ax.text(a, v + 0.8, f"{v:.0f}", ha="center", va="bottom", fontsize=23, color=INK)
        ax.axhline(50, color=MUTED, ls="--", lw=2)
        ax.set_xticks(x, [NAMES[t] + "\n학생" for t in JUDGES], fontsize=24)
        color_ticks(ax)
        ax.set_ylim(30, 72)
        ax.set_title(f"{NAMES[j]} 평가자" + ("" if j != "gemini" else " (3.8 vs 3.6)"), fontsize=29, fontweight="bold",
                     color=COLORS[j], pad=14)
        style(ax)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("쌍대 승률 (%)")
    axes[2].legend([plt.Rectangle((0, 0), 1, 1, color=INK_2), plt.Rectangle((0, 0), 1, 1, color=INK_2, alpha=LIGHT)],
                   ["3.8 Flash", "3.6 Flash"], loc="upper left", frameon=False, fontsize=25)
    save(fig, "69_그림8-31_8.3 평가 결과 - 평가자별 학생 승률.png")


def fig_diag(diag):
    """그림 8-32. 진단 지표: ① 명확한 문제에서 GPT·Claude와 같은 1위를 고른 비율 ② A 위치 답을 1위로 고른 비율."""
    diag = diag.set_index("panel").loc[["f38", "f36"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 9), gridspec_kw={"wspace": 0.3})
    x = np.arange(2)
    for ax, col, ylab, base in ((ax1, "clear_agree_item_pct", "같은 1위를 고른 비율 (%)", None),
                                (ax2, "top1_A_pct", "A 위치 답을 1위로 고른 비율 (%)", 100 / 3)):
        v = diag[col].values
        bars = ax.bar(x, v, width=0.55, color=COLORS["gemini"], edgecolor=COLORS["gemini"], lw=2.5)
        bars[1].set_alpha(LIGHT)
        for a, val in zip(x, v):
            ax.text(a, val + 1.2, f"{val:.1f}", ha="center", va="bottom", fontsize=27, fontweight="bold", color=INK)
        if base:
            ax.axhline(base, color=MUTED, ls="--", lw=2)
            ax.text(1.42, base, "무작위 33.3", va="bottom", ha="right", fontsize=23, color=INK_2)
        ax.set_xticks(x, [SHORT["f38"], SHORT["f36"]], fontsize=25)
        ax.set_ylim(0, 105 if base is None else 70)
        ax.set_ylabel(ylab)
        style(ax)
        ax.tick_params(axis="x", length=0)
    n = int(diag.clear_groups.iloc[0])
    fig.canvas.draw()
    top = ax1.get_position().y1 + 0.05
    for ax, t in ((ax1, f"① 명확한 문제 {n}묶음에서 GPT·Claude와 같은 1위"), (ax2, "② 위치 편향 (최종 순위 1위의 위치)")):
        fig.text(ax.get_position().x0 - 0.05, top, t, fontsize=29, fontweight="bold", color=INK)
    save(fig, "70_그림8-32_8.3 평가 결과 - 진단 지표.png")


def fig_poster(lam, mix_lam, rw_lam):
    """그림 8-S(포스터·발표용). 누출 억제 세 방법: ① 8.1 데이터 비율 ② 8.2 문체 재작성 ③ 8.3 평가자 교체(Gemini 평가자만)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(38, 10.5), gridspec_kw={"width_ratios": [1.15, 1, 0.62], "wspace": 0.22})
    draw_ratio_bars(ax1, mix_lam)
    draw_orig_rw(ax2, rw_lam, orig_main=True)
    for ax in (ax2, ax3):
        ax.set_ylim(-7, 16)
        ax.set_yticks(range(-6, 16, 2))
    ax2.set_ylabel("평가자의 선호 누출 (%p)", fontsize=25, color=INK_2)
    legend_orig_rw(ax2)
    g = lam[(lam.criterion == "overall") & (lam.judge == "gemini")].set_index("panel").loc[["f38", "f36"]]
    lev = sig_levels(g.pp_ci_low, g.pp_ci_high, g.p)   # 비교 대상이 하나라 보정 없음(2 = p < 0.05)
    x = np.arange(2)
    bars = ax3.bar(x, g.pp, width=0.6, color=COLORS["gemini"], edgecolor=COLORS["gemini"], lw=2.5)
    bars[1].set_alpha(LIGHT)
    draw_sig_edges(ax3, x, g.pp, lev, 0.6)
    ax3.errorbar(x, g.pp, yerr=err(g.pp, g.pp_ci_low, g.pp_ci_high), fmt="none", ecolor=INK, elinewidth=2.4, capsize=9)
    for a, v, lo, hi, k in zip(x, g.pp, g.pp_ci_low, g.pp_ci_high, lev):
        y = hi + 0.45 if v >= 0 else lo - 0.45
        ax3.text(a, y, f"{v:+.1f}" + MARK[k], ha="center", va="bottom" if v >= 0 else "top", fontsize=29 if k else 26,
                 fontweight="bold", color=INK if k else INK_2)
    ax3.axhline(0, color=INK, lw=1.8)
    ax3.set_xticks(x, [SHORT["f38"], SHORT["f36"]], fontsize=25)
    ax3.set_ylabel("Gemini 평가자의 선호 누출 (%p)", fontsize=25, color=INK_2)
    style(ax3)
    ax3.tick_params(axis="x", length=0)
    fig.canvas.draw()
    top = ax1.get_position().y1 + 0.05
    for ax, t in ((ax1, "① 학습 데이터의 Gemini 답 비율 줄이기"), (ax2, "② 세 교사 답을 같은 문체로 재작성하기"),
                  (ax3, "③ 평가자를 같은 계열로 바꾸기")):
        fig.text(ax.get_position().x0 - 0.035, top, t, fontsize=31, fontweight="bold", color=INK)
    sig_note(fig)
    save(fig, "71_그림8-S_포스터용 - 선호 누출 억제 세 방법.png")


def main():
    setup()
    fonts()
    lam = pd.read_csv(AN / "family_lambda.csv")
    diff = pd.read_csv(AN / "family_diff.csv")
    fig_lambda(lam, diff)
    fig_seed(pd.read_csv(AN / "family_seed.csv"))
    fig_criteria(lam)
    fig_raw(pd.read_csv(AN / "family_desc.csv"))
    fig_diag(pd.read_csv(AN / "family_diag.csv"))
    fig_poster(lam, pd.read_csv(MIX_AN / "mix_lambda.csv"), pd.read_csv(RW_AN / "rw_lambda.csv"))


if __name__ == "__main__":
    main()
