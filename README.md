# 한국어 합성 데이터 기반 LLM-as-a-Judge의 평가자별 선호 누출 추정

> Estimating Judge-Specific Preference Leakage in LLM-as-a-Judge with Korean Synthetic Data

<p align="center"><img src="description/figures/presentation/slide01_title.png" width="100%"></p>

## Abstract

LLM이 만든 합성 데이터로 학습한 모델을 다시 LLM이 채점하면, 채점 LLM이 자기가 만든 데이터로 배운 모델을 우대하는 **선호 누출**(preference leakage, Li et al., 2026)이 생길 수 있다. 본 연구는 GPT·Claude·Gemini의 한국어 답변으로 학습한 학생 모델 15개를 같은 세 모델이 1\~3위로 평가하게 하고(4,500회), 답변 품질과 제시 위치를 통제하는 순위 로짓 모형으로 평가자별 누출을 추정했다.

- **Gemini 평가자**는 품질·위치가 같은 상대를 이길 확률을 50% → 60%로 판정했다(**+9.8%p**, 95% CI 7.1\~12.5). GPT는 약한 증거(+2.8%p), Claude는 누출이 없었다(−2.0%p).
- 학생을 5번 다시 학습해도(5/5), 답변 길이를 통제해도(+8.8%p), 추정 모형을 바꿔도(+8.6\~+10.7%p) 유지되었다.
- **완화**: 학습 데이터의 출처를 섞으면 누출이 사라지고(Gemini 답 25% 이하 ≈ 0), 문체를 통일하면 절반만 줄며(+9.8 → +4.7%p), 같은 회사의 다른 버전 평가자로 바꾸면 줄지 않았다(+9.8 → +9.6%p).

**주요용어:** 선호 누출, LLM-as-a-Judge, 합성 데이터, 순위 로짓 모형

---

## 1. Introduction

<p align="center"><img src="description/figures/presentation/slide03_background.png" width="100%"></p>
<p align="center"><sub>AI가 가르치고 AI가 채점하는 구조에서 생기는 선호 누출</sub></p>

<p align="center"><img src="description/figures/presentation/slide04_data_vs_preference_leakage.png" width="100%"></p>
<p align="center"><sub>데이터 누출과 선호 누출. 본 연구는 교사와 평가자가 같은 모델인 경우와 같은 계열(같은 회사의 다른 버전)인 경우를 다룬다.</sub></p>

<p align="center"><img src="description/figures/presentation/slide07_research_questions.png" width="100%"></p>
<p align="center"><sub>연구 질문: RQ1 존재 · RQ2 평가자별 차이 · RQ3 일관성 · 확장: 완화 방안</sub></p>

## 2. Related Work

<p align="center"><img src="description/figures/presentation/slide05_motivation.png" width="100%"></p>
<p align="center"><sub>선호 누출은 답변만 보고 알아채기 어렵고, 선행 연구(Li et al., 2026)는 영어 중심·쌍 단위 지표였다.</sub></p>

| 주제 | 참고 논문 |
|---|---|
| 선호 누출 | Li et al. (2026). *Preference Leakage: A Contamination Problem in LLM-as-a-judge.* ICLR 2026 |
| LLM-as-a-Judge | Zheng et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS 2023 |
| 자기 선호 | Panickssery et al. (2024). *LLM Evaluators Recognize and Favor Their Own Generations.* NeurIPS 2024 |
| 위치 편향 | Wang et al. (2024). *Large Language Models are not Fair Evaluators.* ACL 2024 |
| 평가 기준 | Ye et al. (2024). *FLASK: Fine-grained Language Model Evaluation based on Alignment Skill Sets.* ICLR 2024 |
| 순위 모형 | Luce (1959); Plackett (1975); McFadden (1974) |

전체 참고문헌은 [description/poster.html](description/poster.html)에 있다.

## 3. Experimental Setup

<p align="center"><img src="description/figures/presentation/slide08_overview.png" width="100%"></p>
<p align="center"><sub>연구 흐름</sub></p>

<p align="center"><img src="description/figures/presentation/slide10_dataset.png" width="100%"></p>
<p align="center"><sub>데이터: KoAlpaca 한국어 질문에 세 교사가 같은 조건으로 답한 합성 데이터</sub></p>

<p align="center"><img src="description/figures/presentation/slide11_teacher_style_check.png" width="100%"></p>
<p align="center"><sub>전제 검증: 답변만으로 작성 교사를 97% 판별(서식을 지워도 92\~97%)</sub></p>

<p align="center"><img src="description/figures/presentation/slide12_student_training.png" width="100%"></p>
<p align="center"><sub>학생 학습: Qwen3-0.6B-Base, 교사 3 × seed 5 = 학생 15명</sub></p>

<p align="center"><img src="description/figures/presentation/slide13_training_result.png" width="100%"></p>
<p align="center"><sub>학습 결과: 15명 모두 자기 교사의 답에서 loss가 가장 낮음(15/15)</sub></p>

<p align="center"><img src="description/figures/presentation/slide14_llm_as_a_judge.png" width="100%"></p>
<p align="center"><sub>LLM-as-a-Judge: listwise 1\~3위, 제시 순서 3가지, 총 4,500회</sub></p>

## 4. Statistical Model

<p align="center"><img src="description/figures/presentation/slide18_model_and_main_result.png" width="100%"></p>
<p align="center"><sub>순위 로짓 모형: 순위 = 품질 θ + 위치 δ + 같은 계열 λ. θ·δ를 통제하고 남는 λ가 선호 누출이며, 승률 차(%p)로 읽는다.</sub></p>

## 5. Results

<p align="center"><img src="description/figures/presentation/slide15_case1_clear_winner.png" width="100%"></p>
<p align="center"><sub>사례 1: 한 학생만 정답을 맞히면 세 평가자 모두 그 학생을 1위로</sub></p>

<p align="center"><img src="description/figures/presentation/slide16_case2_all_wrong.png" width="100%"></p>
<p align="center"><sub>사례 2: 셋 다 오답이면 Gemini 평가자만 Gemini 학생을 1위로</sub></p>

<p align="center"><img src="description/figures/presentation/slide19_consistency.png" width="100%"></p>
<p align="center"><sub>일관성: 세 모형과 다섯 번의 독립 학습에서 모두 Gemini 평가자의 누출이 나타남</sub></p>

## 6. Mitigating Preference Leakage

<p align="center"><img src="description/figures/presentation/slide20_mitigation.png" width="100%"></p>
<p align="center"><sub>① 교사 데이터 비율 줄이기 ② 문체 통일(재작성) ③ 같은 회사 계열 평가자로 교체(gemini-3.8-flash → 3.6-flash)</sub></p>

## 7. Conclusion

<p align="center"><img src="description/figures/presentation/slide22_answers.png" width="100%"></p>
<p align="center"><sub>연구 질문별 결론</sub></p>

<p align="center"><img src="description/figures/presentation/slide23_implications.png" width="100%"></p>
<p align="center"><sub>AX 실무 시사점: Agent를 배포하기 전에 평가 AI도 점검</sub></p>

**한계.** 0.6B 학생 모델과 Gemini Flash 한 쌍(3.8 ↔ 3.6)의 결과로, 더 큰 학생 모델이나 다른 회사 계열로의 일반화는 추가 검증이 필요하다.

---

## Repository

실행 순서: `data` → `inference`(교사 답) → `classify` / `sft` → `inference`(학생 답) → `judge` → `results`

| 폴더 | 내용 |
|---|---|
| [data/](data/) | KoAlpaca 학습 질문 1,200개, 평가 질문 400개 |
| [inference/](inference/) | 교사 답 생성(GPT·Claude·Gemini), 학생 답 생성 |
| [classify/](classify/) | 답변만으로 교사를 맞히는 분류 실험(로지스틱 회귀, KLUE-RoBERTa) |
| [sft/](sft/) | 학생 학습(Qwen3-0.6B-Base), 교차 loss, 비율 조정·문체 재작성 데이터 |
| [judge/](judge/) | LLM-as-a-Judge 채점과 통계 모형. `--mix` 비율 조정, `--rw` 문체 재작성, `--family` 평가자 교체(gemini-3.6-flash, `analyze_family.py`) |
| [results/](results/) | 요약 표와 그림 |
| [description/](description/) | 전체 연구 기록 [poster.html](description/poster.html), 발표 원고 [slides.html](description/slides.html), 그림 [figures/](description/figures/) |

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# API 키는 .env에 둔다(커밋하지 않음)
```

모든 실험의 설계 근거, 실제 입출력 예시, 세부 결과는 [description/poster.html](description/poster.html)에 있다.
