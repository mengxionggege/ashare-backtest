import json

import pandas as pd
import requests
import vectorbt as vbt

# A股第一个回测：沪深300ETF（510300，华泰柏瑞）日线，Yahoo Finance 公开接口拉取
# 口径说明：
# - 用复权收盘价（adjclose）算收益，避免分红除权造成的假跌幅；实盘成交价是不复权价，略有差异
# - 信号整体后移 1 根K线执行：避免用当日收盘价成交的乐观偏差，也符合 A股 T+1（当日买入次日才能卖）
# - 手续费按 ETF 佣金 0.03% 估算（ETF 免印花税；券商佣金率各异，实盘前按自己账户改）
# - vectorbt 按可碎股成交，未建模 100股一手；初始 10 万元、价格约 4 元时一手影响很小
# - 这是跑通流程的验证回测，不是买卖建议

SYMBOL = "510300.SS"
URL = f"https://query1.finance.yahoo.com/v8/finance/chart/{SYMBOL}"


def load():
    try:
        with open("ashare_510300_5y.json") as f:
            d = json.load(f)
    except FileNotFoundError:
        r = requests.get(URL, params={"range": "5y", "interval": "1d", "events": "div,split"},
                         timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        d = r.json()
        with open("ashare_510300_5y.json", "w") as f:
            json.dump(d, f)
    res = d["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    adj = res["indicators"]["adjclose"][0]["adjclose"]
    df = pd.DataFrame({
        "ts": pd.to_datetime(res["timestamp"], unit="s", utc=True),
        "open": q["open"], "high": q["high"], "low": q["low"],
        "close": q["close"], "adjclose": adj, "volume": q["volume"],
    }).dropna(subset=["close", "adjclose"]).set_index("ts").sort_index()
    return df


def run(name, close, entries, exits):
    # 信号后移 1 根：次日执行
    entries = entries.shift(1, fill_value=False)
    exits = exits.shift(1, fill_value=False)
    pf = vbt.Portfolio.from_signals(close, entries, exits, fees=0.0003, init_cash=100000)
    s = pf.stats()
    print(f"{name}: 收益 {s['Total Return [%]']:.1f}% | 最大回撤 {s['Max Drawdown [%]']:.1f}% | "
          f"交易 {int(s['Total Trades'])} 次 | 胜率 {s['Win Rate [%]']:.0f}% | 最终 ¥{pf.final_value():,.0f}")
    return s


if __name__ == "__main__":
    df = load()
    close = df["adjclose"]
    print(f"数据: {len(df)} 根日线, {df.index[0].date()} ~ {df.index[-1].date()}, "
          f"复权价 {close.iloc[0]:.3f} -> {close.iloc[-1]:.3f}")

    # 策略1：均线交叉 10/30
    fast = vbt.MA.run(close, 10).ma
    slow = vbt.MA.run(close, 30).ma
    run("均线交叉 10/30", close,
        (fast > slow) & (fast.shift(1) <= slow.shift(1)),
        (fast < slow) & (fast.shift(1) >= slow.shift(1)))

    # 策略2：RSI 抄底 30/50
    rsi = vbt.RSI.run(close, 14).rsi
    run("RSI 抄底 30/50", close,
        (rsi < 30) & (rsi.shift(1) >= 30),
        (rsi > 50) & (rsi.shift(1) <= 50))

    # 策略3：趋势过滤（200日线）+ RSI 抄底
    trend = vbt.MA.run(close, 200).ma
    run("趋势过滤+RSI", close,
        (close > trend) & (rsi < 35) & (rsi.shift(1) >= 35),
        (rsi > 55) & (rsi.shift(1) <= 55))

    print(f"一直持有（基准）: {(close.iloc[-1] / close.iloc[0] - 1) * 100:.1f}%")
