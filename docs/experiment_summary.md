# 실험 기록과 재현 범위

| 실험 | 조건 | 횟수 | 결과 |
|---|---|---:|---|
| 기본 학습 | Small·Medium × H1 25/50/100% Polygon 및 H3 R3/R5, Seed 42, 24k | 10 | [용량·조건 비교](../results/model_capacity/comparison.csv) |
| 반복 학습 | Small·Medium × 25/100% Polygon 및 R3/R5 × Seed 43/44, 24k | 16 | [Seed별 결과](../results/multi_seed/multi_seed_results.csv) |
| 학습 연장 | Small·Medium × 25/100% Polygon, Seed 42, 부모 24k→48k | 4 | [고정 예산 비교](../results/extended_training/equal_budget_comparison.csv) |

H3의 Polygon은 같은 모델의 H1 25%를 공유한다. 연장 4회는 별도 초기화 없이 기존 학습을 이어갔다. 학습 배치 16은 병변 8, 허혈성 비병변 4, 대조군 4를 복원추출한다. 표집 의사난수는 매 1,000스텝 블록에서 seed + 블록 시작 스텝으로 재구성한다. H3에서는 원본 마스크의 병변 유무로 표집 풀을 정한다. 증강과 후처리는 사용하지 않았다.

## 평가 및 통계

확률 ≥0.5를 양성으로 예측한다. 개발셋 IS 양성 200볼륨의 macro Dice와 IoU를 계산한다. 미검출은 IS의 TP=0, 오탐은 NC 200볼륨 중 예측 전경이 하나라도 있는 경우다. 개발셋 최고 Dice의 정확한 동률에서는 최초 스텝을 유지했다. 대응 부트스트랩은 동일 양성 볼륨을 20,000회 복원추출하고 percentile 2.5%·97.5%를 사용했다.

24k 범위의 Seed 42 모델 간 Dice 차이는 [대응 분석 CSV](../results/model_capacity/small_vs_medium.csv), H1의 데이터 규모 상호작용은 [H1 상호작용 CSV](../results/model_capacity/h1_interaction.csv)에 있다. 병변 크기 구간은 원본 전경 1–100, 101–500, 501+복셀이다. Seed별 H1/H3 조건 차이는 [H1](../results/multi_seed/h1_seed_comparison.csv)과 [H3](../results/multi_seed/h3_seed_comparison.csv)에 있다. [48k 신뢰구간](../results/extended_training/paired_bootstrap.csv)은 고정 48k에서 비교했다.

## 코드 및 데이터

모델과 표집 함수는 원래 H1 구현에서, 중심점과 디스크 함수는 원래 H3에서 가져왔다. 평가 집계는 동결 지표 코드를 사용한다. Notebook 02의 실행기는 한국어 경로 및 기존 프로젝트 루트 의존성을 없애도록 정리했다. 가중치 키는 동일하며, 공개한 SHA-256으로 확인되는 원본 Polygon 25%·100% Seed 42의 24k 체크포인트는 호환 경로로 복원할 수 있다.

Notebook 01은 로컬 ZIP에서 기존 분할을 재구성한다. 집계 SHA-256은 볼륨 순서, ZIP 스택 서명과 마스크 좌표 해시를 함께 검증한다. 볼륨별 원자료와 사설 분할 목록은 저장소에 포함하지 않았다. 집계 CSV의 기존 신뢰구간을 Notebook 05에서 표시하고, 원래 대응 재표집은 권한이 있는 로컬 평가 CSV로 실행한다.

배포본 검증에서는 다섯 노트북의 기본 셀, CPU 합성 입력의 출력 형태와 BCE+Dice, 두 모델의 파라미터 수를 확인했다. 로컬 제공본에서 재구성한 네 분할이 동결 서명과 일치했으며, 25%의 R3·R5 마스크와 표집 배치를 원래 구현 결과와 대조했다. GPU 본 학습과 개발셋 전체 추론은 배포 검증 과정에서 실행하지 않았다.
