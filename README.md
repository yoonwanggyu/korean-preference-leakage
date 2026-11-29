# 한국어 합성 데이터 기반 LLM-as-a-Judge의 평가자별 선호 누출 추정

*Estimating Judge-Specific Preference Leakage in LLM-as-a-Judge with Korean Synthetic Data*

**윤왕규 · 임현희** · 단국대학교 응용통계학과 · 정보통계학과

[연구 기록](description/poster.html) · [발표 원고](description/slides.html) · [분석 결과](judge/output/analysis/)

## 연구 개요

**LLM은 자기 계열이 만든 데이터로 학습한 모델을 더 높게 평가하는가?** [Li et al. (ICLR 2026)](https://arxiv.org/abs/2502.01534)이 제시한 *선호 누출(preference leakage)*을 한국어 합성 데이터에서 평가자별로 추정했다. 품질과 제시 위치를 통제한 주 분석에서 **Gemini만 Holm 보정 후 유의한 우대(+9.8%p)**를 보였고, 학습 데이터의 교사 출처를 섞었을 때 그 효과가 가장 크게 줄었다.

[실험 설계](#실험-설계) · [핵심 결과](#핵심-결과) · [완화 실험](#완화-실험) · [결과 재현](#결과-재현)

## 실험 설계

1. **데이터와 학습.** [KoAlpaca-v1.1a](https://huggingface.co/datasets/beomi/KoAlpaca-v1.1a)의 같은 질문에 GPT·Claude·Gemini가 각각 답했다. 공통 1,199문항(학습 1,000개, 검증 199개)으로 [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base)를 교사별로 미세조정했다(교사 3종 × seed 42–46 = 학생 15개).
2. **순위 평가.** 모든 학생 모델이 답변을 끝까지 생성한 평가 질문에서 100개를 뽑았다. 같은 seed의 학생 답 세 개를 익명으로 제시하고, 각 답이 A·B·C 위치에 한 번씩 오도록 순서를 바꿨다. 교사와 같은 세 모델이 [FLASK](https://arxiv.org/abs/2307.10928) 기반 네 기준(사실 정확성·질문 충족도·논리성·가독성)과 최종 순위를 매겼다(100문항 × 5 seed × 3순서 × 3평가자 = **4,500건**).
3. **효과 추정.** 최종 순위에 Plackett–Luce 순위 로짓을 적합해 학생별 평균 품질과 평가자별 위치 효과를 통제했다. 평가자별 선호 누출은 품질·위치가 같을 때 자기 계열 학생의 **쌍대 승률과 50%의 차이**로 나타냈다. 신뢰구간은 질문 단위 부트스트랩으로 구했다.

서식을 제거해도 교사 판별 정확도는 92.1–96.5%였고, 학생 모델 15개 모두 자기 교사의 검증 답에서 교차 loss가 가장 낮았다.

## 핵심 결과

| 평가자 | 쌍대 승률 차이 (%p) | 95% 신뢰구간 (%p) | Holm 보정 p |
| :--- | ---: | ---: | ---: |
| GPT | +2.8 | +0.2 ~ +5.3 | 0.076 |
| Claude | −2.0 | −4.4 ~ +0.6 | 0.130 |
| **Gemini** | **+9.8** | **+7.1 ~ +12.5** | **0.003** |

![평가자별 선호 누출 추정치와 95% 신뢰구간, 학습 seed별 추정치][main-figure]

*그림 1. 최종 순위의 모형별 추정치와 seed별 결과. 삼각형은 1위 선택 확률 차이를 나타낸다.*

Gemini의 추정치는 **5개 seed에서 모두 양수**였고, 1위 선택 모형과 쌍 고정효과 모형에서도 양의 효과가 나타났다. 답변 길이(생성 토큰 수)를 추가로 통제한 순위 로짓 추정치는 **+8.8%p**였다.

## 완화 실험

- **[데이터 출처 혼합](judge/output/mix/analysis/mix_summary.json):** Gemini 답 비중을 25%로 낮추고 나머지를 GPT·Claude 답으로 채우자 Gemini의 추정치가 −0.7%p로, 0과 구별되지 않았다.
- **[문체 통일](judge/output/rw/analysis/rw_diff.csv):** 교사 답을 CLOVA X(HCX-005)로 재작성해 다시 학습하자, 같은 평가 항목에서 Gemini의 추정치가 +10.3%p에서 +4.7%p로 줄었다.
- **[같은 계열 평가자 교체](judge/output/family/analysis/family_diff.csv):** Gemini 3.8 Flash를 3.6 Flash로 바꿔도 뚜렷한 감소는 없었다(+9.8 → +9.6%p).

![교사 데이터 혼합 비율, 문체 통일, 같은 계열 평가자 교체에 따른 선호 누출][mitigation-figure]

*그림 2. 세 완화 실험의 추정치. 혼합과 문체 통일 패널은 비교 기준으로 본 실험의 추정치를 표시했다.*

## 결과 재현

저장소 루트에서 실행한다. 포함된 [순위 판정 CSV](judge/output/ranks_long.csv)로 API 호출이나 GPU 없이 주 분석을 다시 실행할 수 있다.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python judge/descriptive.py
python judge/analyze_models.py --boot 1000
```

출력: [`judge/output/analysis/`](judge/output/analysis/) · 주 결과: [`model_results.csv`](judge/output/analysis/model_results.csv)의 `overall` / `PL` 행.

| 경로 | 역할 |
| :--- | :--- |
| [`data/`](data/) · [`inference/`](inference/) | 질문 분할, 교사·학생 답변 생성 |
| [`classify/`](classify/) · [`sft/`](sft/) | 교사 판별, 학생 학습과 교차 loss |
| [`judge/`](judge/) · [`results/`](results/) | 평가 항목 구성, 순위 평가·추정, 그림 생성 |

교사 답변 생성과 재채점에는 `.env`에 설정한 모델별 API 자격 증명이 필요하다. 학생 모델 학습은 CUDA 환경에서 수행했으며 체크포인트는 저장소에 포함하지 않는다.

[main-figure]: <description/figures/29_그림6-I_6.5%20결과%20③%20다섯%20번의%20독립%20학습(seed)에서도%20반복되는가.png>
[mitigation-figure]: <description/figures/71_그림8-S_포스터용%20-%20선호%20누출%20억제%20세%20방법.png>
