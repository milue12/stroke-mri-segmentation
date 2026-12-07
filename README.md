# 허혈성 뇌졸중 MRI 병변 분할

## 1. 프로젝트 개요

허혈성 병변을 DWI에서 어디까지 분할할 수 있는지 검증한 개인 딥러닝 프로젝트다. 학습 데이터가 많을수록 좋아지는지, 병변 경계 대신 중심점을 표시하면 성능이 얼마나 달라지는지 비교했다. [AI Hub 뇌졸중 이미지 합성 데이터](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=71964)의 DWI 부분과 PyTorch, NumPy, Jupyter Notebook을 사용했다. 원래 구현과 실험 정리에는 Codex를 활용했다.

기본 24k 학습 10회, seed 반복 16회, 기존 체크포인트의 24k→48k 연장 4회로 **총 30회**를 기록했다.

## 2. 가설 설정

- **가설 A · 데이터 규모** — 학습 데이터 규모가 증가하면 분할 성능이 개선될 것이다.
- **가설 B · 라벨 표현** — 병변 경계 정보를 보존한 Polygon 라벨이 중심점 기반 라벨보다 높은 분할 성능을 제공할 것이다.

## 3. 실험 실행

256×256 PNG 64장과 JSON의 픽셀 좌표를 볼륨 단위로 맞췄다. 스택 중복과 분할 간 제공 ID 중복을 검사한 뒤, 중첩 학습셋 25%·50%·100%에 각각 1,496·2,992·5,986볼륨을 배정했다. Small 2D U-Net은 483,153개 파라미터를 사용했다. H3의 Polygon·R3·R5는 동일한 25% 학습 볼륨을 공유했다. 평가 기준은 원본 Polygon과 동결 개발셋 400볼륨이며, Dice는 허혈성 양성 200볼륨의 평균이다.

## 4. 실험 수정 및 추가 검증

데이터 증가에 따른 일관된 이득이 보이지 않아 Medium U-Net의 채널 폭을 늘려 2,439,253개 파라미터(약 5.05배)로 재검증했다. Seed 42의 24k 예산 내 개발셋 최고 Dice와 선택 스텝은 아래와 같다.

| 조건 | Small | Medium |
|---|---:|---:|
| H1 25% Polygon | 0.674547 (24,000) | 0.648990 (22,000) |
| H1 50% Polygon | 0.665020 (21,000) | 0.647645 (24,000) |
| H1 100% Polygon | 0.661950 (23,000) | 0.649379 (17,000) |
| H3 R3 | 0.464967 (18,000) | 0.487962 (7,000) |
| H3 R5 | 0.373748 (7,000) | 0.337686 (17,000) |

Seed 43·44에서는 두 모델의 25%·100% Polygon과 R3·R5를 각각 한 번씩 반복했다. 양성 볼륨 ID를 대응한 20,000회 부트스트랩으로 모델·라벨 간 차이를 비교했다. 학습 예산의 영향을 보기 위해 Seed 42의 25%·100%를 24k 체크포인트에서 재개했고, AdamW와 RNG를 복원한 뒤 LR `9e-6`을 유지했다.

| 모델·데이터 | 24k 고정 Dice | 48k 고정 Dice | 48k까지 최고 Dice (탐색적) |
|---|---:|---:|---:|
| Small 25% | 0.674547 | 0.671621 | 0.675839 (43,000) |
| Small 100% | 0.626050 | 0.657340 | 0.676790 (47,000) |
| Medium 25% | 0.629288 | 0.658859 | 0.675860 (47,000) |
| Medium 100% | 0.625757 | 0.659334 | 0.671625 (45,000) |

주 비교는 사전에 정한 48k 고정 체크포인트의 Dice 차이(100%−25%)다.

- Small **-0.014281**, 95% CI [-0.032955, +0.004265]
- Medium **+0.000475**, 95% CI [-0.016625, +0.017586]

[실험 세부 요약](docs/experiment_summary.md) · [학습 곡선](results/extended_training/learning_curves.png)

+### 결과 그래프

**데이터 규모** · Seed 42, 24k 예산 내 최고 체크포인트. 원본 Polygon을 기준으로 양성 개발 볼륨 200개의 평균 Dice를 비교했다.

![H1 25%, 50%, 100%의 Small·Medium 최고 개발 Dice](results/figures/h1_scale_dice.png)

**라벨 표현 방식** · Seed 42, 25% 학습셋, 24k 예산 내 최고 체크포인트. 학습 라벨은 Polygon·Centroid R3·Centroid R5이며, 평가는 원본 Polygon을 기준으로 한다.

![Polygon, Centroid R3, Centroid R5의 최고 개발 Dice](results/figures/h3_label_dice.png)

**학습 예산** · Seed 42, 24k·48k 고정 체크포인트. 25%·100%에서 원본 Polygon 기준 개발 Dice를 비교했다.

![Small·Medium의 24k와 48k 고정 스텝 개발 Dice](results/figures/h1_budget_dice.png)

## 5. 최종 결론

1. **데이터 규모** — 데이터 증가에 따른 일관된 Dice 향상은 확인되지 않았다. 동일 48k에서도 두 모델의 100%−25% 신뢰구간에 0이 포함됐다.
2. **라벨 표현** — Small·Medium 모두 세 seed에서 Polygon > R3 > R5 순서를 보였다.
3. **모델 용량** — 파라미터 증가의 효과는 조건에 따라 달랐다. Seed 42에서 R3 Dice는 높아졌고 양성 볼륨 미검출률도 2.0%에서 5.0%로 증가했다.
4. **학습 예산·평가 조건** — 100% 조건의 고정 Dice는 24k→48k에 두 모델 모두 약 0.03 올랐다. 같은 업데이트 수에서 25%와 100%의 추출량은 각각 8.021와 2.005 epoch 상당이었다. 최고 체크포인트와 고정 스텝을 구분해야 하며, 학습 손실 감소만으로 일반화 개선을 판단할 수 없다.

합성 MRI와 원본 Polygon을 기준으로 한 개발 실험이다. 동일 개발셋을 반복 사용했고, 환자 단위 독립성은 확인되지 않았으며 외부 임상 데이터 평가는 수행하지 않았다. 볼륨 부트스트랩은 환자 내 상관과 seed 간 변동을 반영하지 않는다. 48k 비교는 Seed 42 한정이다.

## 6. 실행 방법

1. Python 3.11 또는 3.12 가상환경에서 `python -m pip install -r requirements.txt`를 실행한다. 실제 GPU 실험에는 BF16을 지원하는 NVIDIA GPU와 CUDA 지원 PyTorch가 필요하다. 기존 기록은 PyTorch 2.9.1+cu128을 사용했다. [PyTorch 설치 안내](https://pytorch.org/get-started/locally/)
2. 데이터 접근이 승인된 환경에서 AI Hub의 안내에 따라 제공본을 준비한다. 2개 분할(Training·Validation), 2개 집단(허혈성·대조군), 2개 타입(영상·라벨)의 DWI ZIP 8개를 원래 파일명으로 `data/aihub/` 아래에 둔다. ZIP 내부는 그대로 보관한다. 승인을 받은 데이터와 결과는 해당 이용 조건에 따라 취급한다. [데이터 이용 안내](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=71964)
3. 루트에서 `jupyter lab`을 실행한다. Notebook 01에서 준비 스위치를 켜면 로컬 분할을 `data/private/splits.json`에 만든다. 기존 제공본과 다른 경우 집계 해시 검증에서 중단된다.
4. Notebook 02에서 모델과 조건을 고르고 `RUN_TRAINING = True`로 명시적으로 실행한다. Notebook 03에서 라벨 비교를 확인하고, Notebook 04에서 체크포인트를 지정해 평가한다. 체크포인트와 상세 CSV는 `runs/`에 저장된다.
5. Notebook 05는 공개 CSV만으로 집계 결과·기존 신뢰구간·그래프를 표시한다. 원본 수치의 부트스트랩 재실행에는 승인된 로컬 볼륨별 CSV가 필요하다. 데이터 없이 실행 가능한 합성 입력은 Notebook 01·03·04·05에, 모델 파라미터 검사는 Notebook 02에 있다.

| Notebook | 실행 내용 |
|---|---|
| [01_data_preprocessing](notebooks/01_data_preprocessing.ipynb) | ZIP·PNG·JSON 검증, 마스크, 동결 분할 |
| [02_unet_training](notebooks/02_unet_training.ipynb) | Small·Medium 학습, 체크포인트 재개·연장 |
| [03_label_representation](notebooks/03_label_representation.ipynb) | 연결 성분, 중심점, R3·R5, 크기별 겹침 |
| [04_model_evaluation](notebooks/04_model_evaluation.ipynb) | BF16 추론, 개발 지표와 시각화, 비공개 CSV |
| [05_statistical_analysis](notebooks/05_statistical_analysis.ipynb) | 집계·Seed 분석, 대응 부트스트랩, 그래프 |

`results/`에는 집계 CSV와 집계 그래프만 포함한다. 원본 데이터, 식별자·볼륨별 평가, 체크포인트, Notebook 실행 출력은 비공개다.

## 7. 라이선스

프로젝트 소유자가 배포 권한을 보유한 코드는 [MIT 라이선스](LICENSE)를 따른다. AI Hub 원본 데이터·라벨과 제3자 자료의 권리는 각 제공처의 조건을 따른다. PyTorch, NumPy, Pillow, JupyterLab은 별도로 설치하는 외부 의존성이며 각 라이선스를 따른다.
