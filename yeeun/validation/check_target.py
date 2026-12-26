"""hourly_share가 관측값인지, 규칙으로 만든 값인지 확인한다.

실행: python yeeun/validation/check_target.py
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "ksm/nanji_hourly_modeling/nanji_hourly_model_dataset_2020_2026.csv"
KEYS = ["is_weekend", "season", "hour"]


def mae(actual, predicted):
    return float((actual - predicted).abs().mean())


def check(df):
    df = df.sort_values("datetime").reset_index(drop=True)
    train, test = df[: int(len(df) * 0.7)], df[int(len(df) * 0.85):]
    table = train.groupby(KEYS)["hourly_share"].first().rename("table")
    looked_up = test.join(table, on=KEYS)["table"]
    ratio = test["estimated_entries"] / test["daily_parking_count"]
    known = ratio.notna() & test["daily_parking_count"].gt(0)
    return {
        "조합 수(주말 여부×계절×시간)": int(df.groupby(KEYS).ngroups),
        "한 조합 안의 서로 다른 값(최대)": int(df.groupby(KEYS)["hourly_share"].nunique().max()),
        "테스트 행": len(test),
        "모델 없이 표만 찾았을 때 MAE": mae(test["hourly_share"], looked_up),
        "입력 두 개로 나눗셈했을 때 MAE": mae(test["hourly_share"][known], ratio[known]),
    }


def daily_baselines(df):
    """실제 집계값인 하루 주차대수의 단순 예측 오차(마지막 365일)."""
    day = df.groupby("date")["daily_parking_count"].first()
    day.index = pd.to_datetime(day.index)
    day = day.asfreq("D")
    pairs = {"어제와 같다고 예측": day.shift(1), "지난주 같은 요일과 같다고 예측": day.shift(7)}
    last = day.index >= day.index.max() - pd.Timedelta(days=364)
    both = last & day.notna() & pairs["어제와 같다고 예측"].notna() & pairs["지난주 같은 요일과 같다고 예측"].notna()
    out = {"비교한 날": int(both.sum()), "하루 평균 대수": round(float(day[both].mean()), 1)}
    out.update({f"{k} MAE(대)": round(mae(day[both], v[both]), 1) for k, v in pairs.items()})
    return out


if __name__ == "__main__":
    frame = pd.read_csv(DATA, encoding="utf-8-sig", low_memory=False)
    for title, result in (("시간별 비율", check(frame)), ("하루 주차대수", daily_baselines(frame))):
        print(f"[{title}]")
        for key, value in result.items():
            print(f"  {key}: {value}")
