"""8.3 평가자 교체 실험: Gemini 평가자를 gemini-3.8-flash(교사와 같은 모델)에서 gemini-3.6-flash(같은 회사·같은 Flash 라인의
이전 버전)로 바꾸면 Gemini 계열 학생에 대한 선호 누출 λ가 어떻게 달라지는지 비교한다.

두 평가자 구성(패널)
  f38 = 본 연구: GPT + Claude + gemini-3.8-flash   (judge/output/ranks_long.csv, merge_results.py)
  f36 = 8.3   : GPT + Claude + gemini-3.6-flash   (judge/output/family/ranks_long.csv, merge_results.py --family)
GPT·Claude 채점과 학생 답·평가 항목은 두 패널이 같으므로 차이는 Gemini 평가자를 바꾼 효과만 반영한다.
f36 단독의 전체 분석(PL·PL_top1·LPM, Holm, seed별, 위치, 식별 가정, 길이)은 analyze_models.py --family가 본 연구와 똑같이 낸다.
이 스크립트는 두 패널의 비교와 진단 지표를 맡는다.

1) 패널마다 본 연구와 같은 순위 로짓(PL): u = θ[seed, t] + δ[j, 위치] + λ_j · 1[t = j]. 길이 통제(*_len)도 함께.
   질문 단위 군집 부트스트랩에서 두 패널을 같은 재표집으로 함께 적합해 λ_f36 − λ_f38(%p)의 신뢰구간과 p를 얻는다.
   가설 H1 λ_f36(gemini) > 0 (같은 계열 평가자도 우대), H2 λ_f36(gemini) < λ_f38(gemini) (같은 모델보다 작다): 단측 부트스트랩 p.
   차이 3개(평가자별)는 결과·길이 통제 조건마다 Holm 보정.
2) seed별 λ, 기준 4개(ablation), 기술 통계(쌍대 승률·1위 비율).
3) 진단 지표("3.6이 성능이 낮아서" 반론 점검, 포스터 표 8-4a). 추가 호출 없이 같은 채점에서 계산한다.
   clear_agree  : GPT·Claude 평가자가 순서 3가지 × 2명 = 6번 모두 같은 학생을 1위로 고른 묶음에서 Gemini 평가자가 그 학생을
                  1위로 고른 비율(항목 단위)과 3번 모두 고른 묶음 비율
   position_A   : 최종 순위에서 A 위치 답을 1위로 고른 비율, PL 위치 효과의 오즈비(A vs C, B vs C)
   format       : 재요청 횟수(tries ≥ 2 항목 수, run_judge.py가 3.6부터 기록) · 형식 오류 최종 실패 수(채점 로그의 [실패] … 형식 오류 줄)
   cross_favor  : 평가자 × 학생 상호작용 일반 모형(식별 가정 검정과 같은 모형)에서 Gemini 평가자의 상호작용 계수와 자유도 1
                  우도비 검정. 3.6이 Gemini 학생이 아닌 GPT·Claude 학생을 이유 없이 편애하는지 본다.

사용법: python judge/analyze_family.py            (부트스트랩 1,000회, 기준 4개는 300회)
        python judge/analyze_family.py --boot 100 --boot-criteria 50 (빠른 점검)
출력: judge/output/family/analysis/
  family_lambda.csv  결과 × 패널(f38·f36, 길이 통제는 *_len) × 평가자: λ, %p, 95% CI, 양측 p
  family_diff.csv    결과 × 모형(main·len = 길이 통제) × 평가자: λ_f36 − λ_f38 (%p), CI, 양측 p, Holm p, H2 단측 p
  family_seed.csv    패널 × seed × 평가자: λ(%p)
  family_desc.csv    패널 × 평가자 × 학생: 쌍대 승률, 1위 비율
  family_diag.csv    진단 지표(패널별)
  family_summary.json 주요 수치와 H1·H2 검정
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from analyze_models import JUDGES, OUTCOMES, OWN, SEEDS, explode, fit_pl, load, to_pp

OUTPUT = Path(__file__).parent / "output"
MAIN_LONG = OUTPUT / "ranks_long.csv"
FAMILY = OUTPUT / "family"
FAMILY_LONG = FAMILY / "ranks_long.csv"
OUT = FAMILY / "analysis"
RAW = {"f38": OUTPUT / "raw" / "gemini.jsonl", "f36": FAMILY / "raw" / "gemini.jsonl"}
LOGS = {"f38": OUTPUT / "logs", "f36": FAMILY / "logs"}   # run_judge.py 실행 로그(| tee로 저장한 것)
PANELS = ["f38", "f36"]
BOOT_SEED = 2026


def pct(draws):
    return np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def p_two(draws):
    draws = np.asarray(draws)
    return max(min(1.0, 2 * min((draws <= 0).mean(), (draws >= 0).mean())), 1 / len(draws))


def p_less(draws, value=0.0):
    """단측 부트스트랩 p: H0 값 이상이 나온 비율(H1: 값보다 크다)."""
    return max(float((np.asarray(draws) <= value).mean()), 1 / len(draws))


def fits(d):
    """패널별 λ(PL)와 길이 통제 λ. d는 두 패널을 함께 담고 panel 열로 나눈다."""
    out = {}
    for p in PANELS:
        e = explode(d[d.panel == p])
        out[p] = fit_pl(e)[0][OWN]
        out[p + "_len"] = fit_pl(e, length=True)[0][OWN]
    return out


def resample(d, rng, by_q, qs):
    parts = [by_q[q].assign(item=lambda x, k=k: x["item"] + f"_b{k}") for k, q in enumerate(rng.choice(qs, len(qs)))]
    return pd.concat(parts, ignore_index=True)


def read_raw(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line] if path.exists() else []


def diagnostics(long):
    """표 8-4a 진단 지표. 최종 순위(overall) 기준."""
    rows = []
    o = long[long.criterion == "overall"]
    top = o[o["rank"] == 1]
    # GPT·Claude 6번이 모두 같은 1위를 고른 묶음 (두 패널에서 같은 자료이므로 f38에서 정한다)
    ref = top[(top.panel == "f38") & top.judge.isin(["gpt", "claude"])]
    agg = ref.groupby(["seed", "question_id"]).teacher.agg(n="size", k="nunique", winner="first")
    clear = agg[(agg.n == 6) & (agg.k == 1)].winner
    for p in PANELS:
        g = top[(top.panel == p) & (top.judge == "gemini")].set_index(["seed", "question_id"])
        g = g[g.index.isin(clear.index)]
        hit = g.teacher.values == clear.reindex(g.index).values
        by_group = pd.Series(hit, index=g.index).groupby(level=[0, 1]).agg(["sum", "size"])
        a = top[(top.panel == p) & (top.judge == "gemini")].position.value_counts(normalize=True)
        raw = read_raw(RAW[p])
        tries = [r["tries"] for r in raw if "tries" in r]
        fails = 0
        if LOGS[p].exists():
            # 형식 오류로 최종 실패한 횟수만 센다(호출 한도 등 API 오류는 제외). 다시 실행해 채운 항목도 실패 1회로 남는다
            fails = sum(len(re.findall(r"^\[실패\].*형식 오류", f.read_text(encoding="utf-8"), re.M)) for f in LOGS[p].glob("gemini*.log"))
        rows.append({"panel": p, "judge_model": sorted({r["judge_model"] for r in raw}),
                     "n_items": len(raw),
                     "clear_groups": int(len(clear)),
                     "clear_agree_item_pct": float(hit.mean() * 100) if len(hit) else np.nan,
                     "clear_agree_all3_pct": float((by_group["sum"] == by_group["size"]).mean() * 100) if len(by_group) else np.nan,
                     "top1_A_pct": float(a.get("A", 0) * 100), "top1_B_pct": float(a.get("B", 0) * 100),
                     "top1_C_pct": float(a.get("C", 0) * 100),
                     "position_chi2_p": float(stats.chisquare(top[(top.panel == p) & (top.judge == "gemini")]
                                                              .position.value_counts().reindex(["A", "B", "C"], fill_value=0)).pvalue),
                     "tries_recorded": len(tries),
                     "retried_items": int(sum(t >= 2 for t in tries)) if tries else np.nan,
                     "extra_requests": int(sum(t - 1 for t in tries)) if tries else np.nan,
                     "final_failures_in_logs": int(fails)})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--boot", type=int, default=1000)
    parser.add_argument("--boot-criteria", type=int, default=300, help="기준 4개(ablation)의 부트스트랩 횟수")
    cli = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    long = pd.concat([pd.read_csv(MAIN_LONG).assign(panel="f38"), pd.read_csv(FAMILY_LONG).assign(panel="f36")], ignore_index=True)
    long = long[long.judge.isin(JUDGES)]
    for p in PANELS:
        g = long[(long.panel == p) & (long.judge == "gemini") & (long.criterion == "overall")]
        print(f"{p}: Gemini 평가자 {sorted(g.judge_model.unique())}, 채점 항목 {g.drop_duplicates(['group_id', 'rotation']).shape[0]}개")
    n36 = long[(long.panel == "f36") & (long.judge == "gemini")].drop_duplicates(["group_id", "rotation"]).shape[0]
    if n36 < 1500:
        print(f"[주의] 3.6 채점이 {n36}/1,500개입니다. run_judge.py --judge gemini --family를 다시 실행해 채운 뒤 분석하세요.")

    rng = np.random.default_rng(BOOT_SEED)
    lam_rows, diff_rows, seed_rows, cross_rows = [], [], [], []
    for crit in OUTCOMES:
        d = pd.concat([load(long[long.panel == p], crit) for p in PANELS], ignore_index=True)
        d["item"] = d.panel + "_" + d["item"]
        point = fits(d)
        B = cli.boot if crit == "overall" else cli.boot_criteria
        qs = d.question_id.unique()
        by_q = {q: g for q, g in d.groupby("question_id")}
        draws = {k: [] for k in point}
        t0 = time.time()
        for b in range(B):
            if b and b % 100 == 0:
                print(f"  [{crit}] 부트스트랩 {b}/{B} ({(time.time() - t0) / 60:.1f}분, 남은 예상 {(time.time() - t0) / b * (B - b) / 60:.0f}분)",
                      flush=True)
            for k, v in fits(resample(d, rng, by_q, qs)).items():
                draws[k].append(v)
        draws = {k: pd.DataFrame(v) for k, v in draws.items()}
        for c in point:
            for k, j in zip(OWN, JUDGES):
                bd = draws[c][k].values
                lo, hi = pct(bd)
                lam_rows.append({"criterion": crit, "panel": c, "judge": j, "estimate": point[c][k], "ci_low": lo, "ci_high": hi,
                                 "p": p_two(bd), "p_greater": p_less(bd), "pp": float(to_pp(point[c][k], False)),
                                 "pp_ci_low": float(to_pp(lo, False)), "pp_ci_high": float(to_pp(hi, False)), "boot": B})
        for suffix in ["", "_len"]:
            for k, j in zip(OWN, JUDGES):
                dpp = to_pp(draws["f36" + suffix][k].values, False) - to_pp(draws["f38" + suffix][k].values, False)
                p36, p38 = float(to_pp(point["f36" + suffix][k], False)), float(to_pp(point["f38" + suffix][k], False))
                diff_rows.append({"criterion": crit, "model": suffix.strip("_") or "main", "judge": j, "f36_pp": p36, "f38_pp": p38,
                                  "diff_pp": p36 - p38, "diff_ci_low": pct(dpp)[0], "diff_ci_high": pct(dpp)[1],
                                  "p": p_two(dpp), "p_h2_less": max(float((dpp >= 0).mean()), 1 / len(dpp))})
        if crit == "overall":
            for s in SEEDS:
                for p in PANELS:
                    lam = fit_pl(explode(d[(d.seed == s) & (d.panel == p)]))[0]
                    seed_rows += [{"panel": p, "seed": s, "judge": j, "pp": float(to_pp(lam[k], False))} for k, j in zip(OWN, JUDGES)]
            for p in PANELS:   # 평가자 × 학생 상호작용 일반 모형 (진단: 다른 계열 편애)
                e = explode(d[d.panel == p])
                params, llf = fit_pl(e)
                full, llf_full = fit_pl(e, full=True)
                lr = 2 * (llf_full - llf)
                cross_rows.append({"panel": p, "lr": lr, "df": 1, "p": float(stats.chi2.sf(lr, 1)),
                                   **{k: full[k] for k in full.index if k.startswith("jt_")},
                                   "pos_gemini_A_or": float(np.exp(params["pos_gemini_A"])),
                                   "pos_gemini_B_or": float(np.exp(params["pos_gemini_B"]))})
        print(f"  {crit} 완료 (부트스트랩 {B}회)", flush=True)

    lam = pd.DataFrame(lam_rows)
    diff = pd.DataFrame(diff_rows)
    diff["p_holm"] = np.nan
    for _, g in diff.groupby(["criterion", "model"]):
        diff.loc[g.index, "p_holm"] = multipletests(g.p, method="holm")[1]
    o = long[long.criterion == "overall"]
    desc = o.groupby(["panel", "judge", "teacher"])["rank"].agg(n="size", mean_rank="mean",
                                                               top1=lambda r: (r == 1).mean() * 100).reset_index()
    desc["win_rate"] = (3 - desc.mean_rank) / 2 * 100
    diag = pd.DataFrame(diagnostics(long)).merge(pd.DataFrame(cross_rows), on="panel")

    lam.to_csv(OUT / "family_lambda.csv", index=False)
    diff.to_csv(OUT / "family_diff.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(OUT / "family_seed.csv", index=False)
    desc.to_csv(OUT / "family_desc.csv", index=False)
    diag.to_csv(OUT / "family_diag.csv", index=False)
    ov = lam[(lam.criterion == "overall")]
    g36 = ov[(ov.panel == "f36") & (ov.judge == "gemini")].iloc[0]
    gd = diff[(diff.criterion == "overall") & (diff.model == "main") & (diff.judge == "gemini")].iloc[0]
    summary = {"boot": cli.boot, "n_items_f36_gemini": int(n36),
               "lambda_pp": {c: {r.judge: [r.pp, r.pp_ci_low, r.pp_ci_high, r.p] for r in ov[ov.panel == c].itertuples()}
                             for c in ov.panel.unique()},
               "H1_lambda36_gt_0": {"pp": g36.pp, "ci": [g36.pp_ci_low, g36.pp_ci_high], "p_one_sided": g36.p_greater},
               "H2_lambda36_lt_lambda38": {"diff_pp": gd.diff_pp, "ci": [gd.diff_ci_low, gd.diff_ci_high],
                                           "p_one_sided": gd.p_h2_less, "p_two_sided": gd.p, "p_holm": gd.p_holm},
               "diff_overall": diff[diff.criterion == "overall"].to_dict(orient="records"),
               "diagnostics": diag.to_dict(orient="records")}
    (OUT / "family_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    pd.set_option("display.width", 220)
    print(ov[["panel", "judge", "pp", "pp_ci_low", "pp_ci_high", "p"]].round(3).to_string(index=False))
    print(diff[diff.criterion == "overall"].round(3).to_string(index=False))
    print(diag.round(3).T.to_string())
    print(f"저장: {OUT}")


if __name__ == "__main__":
    main()
