"""Revalue the frozen free-cash B orders and 120-day control under open/OHLC4 and 0/5 bp."""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
LOW = HERE.parent / "low_range"
PRIMARY = "native_free_cash_0bp"


def market(prices):
    names = sorted(set(prices["symbol"]) - {"^GSPC"})
    all_names = names + ["^GSPC"]
    dates = sorted(set(prices["session"].cast(pl.String)))

    def matrix(field):
        return (
            prices.pivot(index="session", on="symbol", values=field)
            .sort("session")
            .select(all_names)
            .to_numpy()
        )

    return names, dates, {k: matrix(k) for k in ("close", "width", "ohlc4", "open")}


def replay(panel, history, reference_orders, starting, fill_rule, fee_bp, strategy):
    names, dates, arrays = panel
    columns = {s: i for i, s in enumerate(names)}
    close, fill, width = arrays["close"], arrays[fill_rule], arrays["width"]
    dates_used = sorted(history["date"].unique())
    index = dates.index(dates_used[0])
    assert dates[index : index + len(dates_used)] == dates_used
    shares = np.zeros((50, len(names)))
    seed = [int(alias.split("_")[1]) - 1 for alias in starting]
    shares[:, seed] = 20_000 / close[index - 1, seed]
    cash = np.zeros(50)
    rows = []
    for j, day in enumerate(dates_used):
        i = index + j
        h = history.filter(pl.col("date") == day).sort("user")
        assert h["user"].to_list() == list(range(1, 51))
        weights = np.zeros_like(shares)
        if strategy == "b":
            for k, (symbols, ws) in enumerate(h.select("symbols", "fill_weights").iter_rows()):
                weights[k, [columns[s] for s in symbols]] = ws
        else:
            weights[:, [columns[s] for s in reference_orders[day].split(",")]] = 0.4
        active = weights.any(axis=0) | shares.any(axis=0)
        for ix, arr in ((i - 1, close), (i, close), (i, fill), (i, width)):
            assert np.isfinite(arr[ix, :-1][active]).all()
        # Missing bars for a never-held name do not alter portfolio value.
        old_value = shares * np.nan_to_num(fill[i, :-1])
        before = cash + old_value.sum(axis=1)
        starting_nav = cash + shares @ np.nan_to_num(close[i - 1, :-1])
        old = old_value / before[:, None]
        hold = h["fallback_held"].to_numpy() if strategy == "b" else np.zeros(50, dtype=bool)
        weights[hold] = old[hold]
        # Post-fee value times target weight is the dollar amount invested at fill.
        z = np.ones(50)
        for _ in range(6):
            traded = np.abs(weights * z[:, None] - old).sum(axis=1)
            z = 1 - traded * fee_bp / 10_000
        traded = np.abs(weights * z[:, None] - old).sum(axis=1)
        assert np.max(np.abs(z + traded * fee_bp / 10_000 - 1)) < 1e-12
        nav_after_fee = before * z
        shares = np.divide(
            weights * nav_after_fee[:, None], fill[i, :-1], out=np.zeros_like(shares), where=active
        )
        cash = nav_after_fee * (1 - weights.sum(axis=1))
        nav = cash + shares @ np.nan_to_num(close[i, :-1])
        ret = nav / starting_nav - 1
        stock_width = weights @ np.nan_to_num(width[i, :-1])
        cap = np.maximum(0, width[i, -1] + h["range_allowance"].to_numpy())
        risk = stock_width <= cap + 1e-12
        hit = ret - (close[i, -1] / close[i - 1, -1] - 1) >= h["excess_return_target"].to_numpy()
        rows.append(
            pl.DataFrame(
                {
                    "date": [day] * 50,
                    "user": h["user"],
                    strategy + "_risk": risk,
                    strategy + "_return": hit,
                    strategy + "_joint": risk & hit,
                    strategy + "_ret": ret,
                    strategy + "_stock_traded": traded,
                }
            )
        )
    return pl.concat(rows)


def main():
    source = json.loads((HERE / "source_audit.json").read_bytes())
    with (HERE / "free_orders.parquet").open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == source["free_orders_sha256"]
    orders = pl.read_parquet(HERE / "free_orders.parquet")
    prices = market(pl.read_parquet(LOW / "market.parquet"))
    reference_orders = dict(
        pl.read_parquet(LOW / "orders.parquet")
        .filter(pl.col("arm") == "range120_k2")
        .select("date", "symbols")
        .iter_rows()
    )
    original = pl.read_parquet(HERE / "profile_pairs.parquet").filter(pl.col("protocol") == PRIMARY)
    out = []
    for month, meta in source["native_runs"].items():
        data = orders.filter(pl.col("date").str.starts_with(month))
        seed = meta["initial_seed_basket"][0]["symbols"]
        for fill in ("ohlc4", "open"):
            for fee in (0, 5):
                item = {
                    "period": month,
                    "days": data["date"].n_unique(),
                    "account_days": data.height,
                    "fill": fill,
                    "fee_bp": fee,
                }
                for arm in ("b", "two"):
                    got = replay(prices, data, reference_orders, seed, fill, fee, arm)
                    if fill == "ohlc4" and fee == 0:
                        expect = original.filter(pl.col("date").str.starts_with(month)).sort(
                            "date", "user"
                        )
                        assert got.select("date", "user").equals(expect.select("date", "user"))
                        for k in ("risk", "return", "joint", "ret"):
                            np.testing.assert_allclose(
                                got[arm + "_" + k], expect[arm + "_" + k], atol=2e-12, rtol=0
                            )
                    for k in ("risk", "return", "joint", "stock_traded"):
                        item[arm + "_" + k] = got[arm + "_" + k].mean()
                    item[arm + "_terminal"] = (
                        got.group_by("user")
                        .agg(((pl.col(arm + "_ret") + 1).product() - 1).alias("net"))["net"]
                        .mean()
                    )
                out.append(item)
    months = pl.DataFrame(out)
    for title, window in (
        ("2025 extension", ["2025-06", "2025-12"]),
        ("Aug–Oct", ["2026-08", "2026-09", "2026-10"]),
        ("All five", ["2025-06", "2025-12", "2026-08", "2026-09", "2026-10"]),
        ("Two Octobers", ["2025-10", "2026-10"]),
        ("All six", ["2025-06", "2025-10", "2025-12", "2026-08", "2026-09", "2026-10"]),
    ):
        if not set(window) <= set(months["period"]):
            continue
        for (fill, fee), x in months.filter(pl.col("period").is_in(window)).group_by(
            "fill", "fee_bp"
        ):
            item = {
                "period": title,
                "days": x["days"].sum(),
                "account_days": x["account_days"].sum(),
                "fill": fill,
                "fee_bp": fee,
            }
            for arm in ("b", "two"):
                for k in ("return", "risk", "joint", "stock_traded"):
                    item[arm + "_" + k] = np.average(x[arm + "_" + k], weights=x["account_days"])
                item[arm + "_terminal"] = x[arm + "_terminal"].mean()
            out.append(item)
    pl.DataFrame(out).sort("period", "fill", "fee_bp").write_csv(
        HERE / "fill_and_fee_sensitivity.csv"
    )
    available = {r["period"] for r in out}
    selected = next(name for name in ("All six", "All five", "Aug–Oct") if name in available)
    caption = {"All six": "六个整月", "All five": "五个整月", "Aug–Oct": "2026 年八至十月"}[
        selected
    ]
    lines = [
        "# 成交价与费用的敏感性",
        "",
        f"{caption}按原版自由现金 B 和 120 日双股规则的原始指令重新结算。"
        "每月两边使用相同的初始持仓，持股和现金在月内连续结转。原始指令基于四价均值、"
        "零费率账户生成；替代成交价和费率下复用这些已提交的股票及权重。",
        "",
        "| 成交口径 | 每美元股票成交额费用 | B / 双股联合达标 | B / 双股平均月末收益 |",
        "|---|---:|---:|---:|",
    ]
    for r in sorted(out, key=lambda item: (item["fill"], item["fee_bp"])):
        if r["period"] == selected:
            fill_name = "开高低收均价" if r["fill"] == "ohlc4" else "开盘价"
            lines.append(
                f"| {fill_name} | {r['fee_bp']} 基点 | {r['b_joint']:.2%} / "
                f"{r['two_joint']:.2%} | {r['b_terminal']:.2%} / {r['two_terminal']:.2%} |"
            )
    funded = next(r for r in out if (r["period"], r["fill"], r["fee_bp"]) == (selected, "ohlc4", 5))
    lines.extend(
        [
            "",
            "重放原始口径时，对每个账户、每一天的收益和两项目标判定进行了逐项核对。"
            "五基点等于每 1 万美元买入或卖出股票收 5 美元，现金变动本身无手续费。"
            "先扣除股票成交的实际费用，再按净值比例分配股票与现金。",
            "",
            f"按四价均值并计入五基点费用时，B 每日平均买卖股票合计占成交前净值 "
            f"{funded['b_stock_traded']:.2%}，双股占 {funded['two_stock_traded']:.2%}。"
            f"对应每日平均费用分别为成交前净值的 {5 * funded['b_stock_traded']:.2f} "
            f"和 {5 * funded['two_stock_traded']:.2f} 个基点。买入与卖出分别计量。",
            "",
            "运行 `python replay_orders.py` 可用随附的真实模型成交权重和行情重建此表。"
            "[全部分月与合并口径](fill_and_fee_sensitivity.csv)",
            "",
        ]
    )
    (HERE / "execution_sensitivity.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
