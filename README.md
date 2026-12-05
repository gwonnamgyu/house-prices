# House Prices 특성 공학 실험

미국 Ames의 매매가격(USD)을 선형회귀와 랜덤 포레스트로 예측합니다.
Python 3.12에서 저장소 폴더를 열고 아래 명령을 순서대로 실행합니다.

```powershell
python -m pip install -r requirements.txt
python experiment.py
python plots.py
```

[Kaggle 데이터와 변수 설명](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)
의 train.csv를 루트에 두거나, 파일 없이 실행하면 [공개 사본](https://github.com/Rswcf/houseprices_kaggle/blob/master/train.csv)을 내려받습니다.
줄바꿈 정규화 후 SHA-256을 검사합니다. 원본 데이터의 이용 조건은 대회 규정을 따릅니다.

## 실험 및 재현

시드 42, 학습 1,168건, 테스트 292건, 동일한 5겹 교차검증을 사용했습니다.
Base는 완전한 수치형 12개입니다. Exp-1~3은 수치형 14개와 범주형 5개에 파생 변수 3개를 더합니다.
Median부터 Raw19까지는 Exp-1의 한 조건만 바꿉니다. All은 해당 실험에서 변수 선택만 끕니다.
Grid는 필수 조합 중 RF 검증 RMSE가 가장 낮은 조합을 튜닝합니다. 진단 실험은 최종 후보에 포함하지 않습니다.

결과는 results에 생성됩니다. metrics.csv의 train, cv, sd, gap은 폴드 학습 RMSE 평균, 검증 RMSE 평균, 검증 표준편차, 검증−학습 차이입니다.
n은 최종 입력 열 수이며 rmse, mae, r2는 테스트 지표입니다. winner는 테스트 전 결정합니다.
grid.csv의 score는 음의 RMSE입니다. folds.csv는 개별 폴드 결과입니다.
plots.py는 학습 EDA, 변수 중요도 그림과 가격대별 테스트 오차표를 만듭니다.
운영체제나 선형대수 라이브러리에 따라 미세한 수치 차이가 있을 수 있습니다.

## 주요 결과

교차검증으로 선택한 Grid RF의 테스트 RMSE는 29,718달러, MAE는 17,977달러입니다.
Base RF는 각각 28,109달러, 18,212달러였습니다. 고가 구간에서 오차가 커져 두 지표의 평가가 달랐습니다.
