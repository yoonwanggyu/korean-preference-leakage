# 한국어 합성 데이터 기반 LLM-as-a-Judge의 평가자별 선호 누출 추정

> Estimating Judge-Specific Preference Leakage in LLM-as-a-Judge with Korean Synthetic Data

## Abstract

LLM이 생성한 합성데이터로 학습한 모델을 다시 LLM이 채점하는 LLM-as-a-Judge 평가에서는 채점 LLM이 자기 데이터로 학습한 모델을 우대하는 선호 누출(preference leakage)이 보고되었으나, 관련 연구는 주로 영어로 이루어져 한국어 데이터에서의 양상은 충분히 다뤄지지 않았다. 본 연구는 GPT, Claude, Gemini의 한국어 답변으로 각각 학습한 학생 모델 15개를 같은 세 모델이 평가하도록 하였다. 평가자는 한 질문에 대한 세 학생의 답변을 FLASK 기반 네 기준(사실 정확성, 질문 충족도, 논리성, 가독성)과 이를 종합한 최종 순위에서 각각 1\~3위로 매겼다(listwise 평가 4,500회). 이를 세 평가자가 공통으로 인정한 학생별 답변 품질과 답변이 프롬프트에 놓인 순서를 통제하며 평가자별 자기 계열 우대를 동시에 추정하는 순위 로짓 모형으로 분석하였다. 그 결과 최종 순위에서 Gemini 평가자는 품질이 같은 상대에 대해 자기 계열 학생의 승률을 9.8%p(95% 신뢰구간 7.1\~12.5) 높게 판정하였고, 이는 5회 반복 학습과 답변의 생성 토큰 수를 통제한 뒤에도 유지되었다. 예를 들어 세 학생이 모두 핵심인 삼투압 조절을 설명하지 못한 '민물고기는 왜 바다에서 살 수 없는가' 질문에서 GPT와 Claude 평가자는 제시 순서를 바꾼 세 번 모두 GPT 학생을 1위로 판정하였으나, Gemini 평가자만 세 번 모두 Gemini 학생을 1위로 판정하였다. 반면 GPT 학생만 핵심 기전(IgE 면역 반응)을 맞힌 메밀 알레르기 질문에서는 세 평가자가 아홉 번 모두 GPT 학생을 1위로 판정하여, 평가자들이 내용의 우열은 공통으로 가려내며 자기 계열 우대는 우열이 분명하지 않은 답변 사이에서 나타날 수 있음을 시사하였다. 자기 계열 평가자의 승률에서 다른 두 평가자의 평균을 뺀 단순 비교에서는 GPT(4.3%p)와 Claude(1.8%p)도 선호를 보였으나, 이는 Gemini 평가자가 자기 학생을 올리며 다른 학생의 승률을 함께 낮춘 몫이 기준선에 섞인 결과로, 이를 분리한 모형에서는 유의하지 않았다. 이는 한국어 데이터로 학습한 모델의 평가에서 평가자 선택만으로 학생 모델 간 성능 순위가 바뀔 수 있음을 보여 주며, 생성 모델과 다른 계열의 평가자를 쓰고 답변 순서를 바꿔 가며 반복 평가하는 설계가 필요함을 시사한다.

**주요용어:** 선호 누출(preference leakage), LLM-as-a-Judge, 합성데이터, 순위 로짓 모형


---

## 1. 방법론

<p align="center"><img src="description/figures/presentation/slide08_overview.png" width="100%"></p>
<p align="center"><sub>교사(GPT·Claude·Gemini)만 다른 학생 15명(Qwen3-0.6B-Base, seed 5개)을 만들고, 교사와 같은 세 모델이 학생 답을 1\~3위로 판정</sub></p>

<p align="center"><img src="description/figures/presentation/slide14_llm_as_a_judge.png" width="100%"></p>
<p align="center"><sub>LLM-as-a-Judge: FLASK 기반 4개 기준 + 최종 순위, 제시 순서 3가지, 총 4,500회</sub></p>

## 2. 추정 모형과 결과

<p align="center"><img src="description/figures/presentation/slide18_model_and_main_result.png" width="100%"></p>
<p align="center"><sub>순위 로짓 모형으로 품질(θ)과 제시 위치(δ)를 통제하고 남는 λ를 선호 누출로 추정. Gemini 평가자 +9.8%p</sub></p>

<p align="center"><img src="description/figures/presentation/slide19_consistency.png" width="100%"></p>
<p align="center"><sub>추정 모형을 바꾸고 학생을 다시 학습해도 Gemini 평가자의 누출은 그대로</sub></p>

## 3. 완화 방법

<p align="center"><img src="description/figures/presentation/slide20_mitigation.png" width="100%"></p>
<p align="center"><sub>데이터 출처 혼합이 가장 효과적, 문체 통일은 절반만 감소, 같은 회사 계열 평가자(gemini-3.6-flash)로 교체는 효과 없음</sub></p>

## 4. 실무 시사점

<p align="center"><img src="description/figures/presentation/slide23_implications.png" width="100%"></p>
<p align="center"><sub>AI가 매긴 점수를 의사결정에 쓰기 전에, 그 점수에 선호 누출이 있는지 점검 필요</sub></p>
