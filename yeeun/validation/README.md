# 개인 후속 개선 — 시계열 예측 검증

팀 원본 모델과 데이터는 변경하지 않았습니다. 기존 시간별 예측 코드에서 별도로 검증 가능한 1시간 앞 예측 벤치마크를 추가합니다.

- 시점 t의 현재/1시간/24시간 전 점유율과 다음 시간의 달력 정보만 사용합니다.
- 시간 순서대로 학습 / 검증 / 테스트를 분리하고 경계에서 1시간 타깃 중복을 제거합니다.
- 단순 지속 예측(current occupancy)과 랜덤포레스트를 MAE/RMSE로 비교합니다.
- 기존 hourly_share는 추정·파생 변수일 수 있으므로 기본적으로 proxy로 명시합니다. 현장 관측값 검증 전 실제 예측 정확도를 주장하지 않습니다.
- 단일 주차장 시간별 시계열, 중복 없는 타임스탬프, 0~1 점유율이 필요합니다.

```sh
pip install pandas numpy scikit-learn
python -m unittest discover -s yeeun/validation
python yeeun/validation/forecast_benchmark.py ksm/nanji_hourly_modeling/nanji_hourly_model_dataset_2020_2026.csv --output benchmark.json
```

테스트는 합성 시계열을 사용합니다. 저장소의 시간별 데이터로 실행한 결과와 한계는 [RESULTS.md](RESULTS.md)에 있습니다. 실시간 공공 API는 실행 검증하지 않았습니다.
