import json

import pandas as pd
import requests
import vectorbt as vbt

# 60日均线跨标的验证：同一规则、同一口径，换 4 个 A股宽基ETF 重测
# 口径与 backtest_ashare.py 一致：Yahoo 日线近5年、复权价、信号后移1日、初始 ¥100,000、佣金0.03%估算、未建模100股一手
# 目的：检验 510300 上 60日线 +21.4% 是不是只合那一段行情（过拟合）。不是买卖建议。

SYMBOLS = [
    ("510300.SS", "沪深300ETF"),
    ("510050.SS", "上证50ETF"),
    ("510500.SS", "中证500ETF"),
    ("159915.SZ", "创业板ETF"),
    ("588000.SS", "科创50ETF"),
]


def load(symbol):
    cache = f"ashare_{symbol.replace('.', '_')}_5y.json"
    try:
        with open(cache) as f:
            d = json.load(f)
    except FileNotFoundError:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        r = requests.get(url, params={"range": "5y", "interval": "1d", "events": "div,split"},
                         timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        d = r.json()
        with open(cache, "w") as f:
            json.dump(d, f)
    res = d["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    adj = res["indicators"]["adjclose"][0]["adjclose"]
    return pd.DataFrame({
        "ts": pd.to_datetime(res["timestamp"], unit="s", utc=True),
        "close": q["close"], "adjclose": adj,
    }).dropna(subset=["close", "adjclose"]).set_index("ts").sort_index()


def ma_run(close, period):
    ma = vbt.MA.run(close, period).ma
    entries = ((close > ma) & (close.shift(1) <= ma.shift(1))).shift(1, fill_value=False)
    exits = ((close < ma) & (close.shift(1) >= ma.shift(1))).shift(1, fill_value=False)
    pf = vbt.Portfolio.from_signals(close, entries, exits, fees=0.0003, init_cash=100000)
    s = pf.stats()
    return s["Total Return [%]"], s["Max Drawdown [%]"], int(s["Total Trades"]), pf.final_value()


if __name__ == "__main__":
    for symbol, name in SYMBOLS:
        try:
            df = load(symbol)
        except Exception as e:
            print(f"{name} {symbol}: 拉取失败 {type(e).__name__} {e}")
            continue
        close = df["adjclose"]
        hold = (close.iloc[-1] / close.iloc[0] - 1) * 100
        r60, dd60, t60, f60 = ma_run(close, 60)
        r20, dd20, t20, f20 = ma_run(close, 20)
        print(f"{name} {symbol}: {len(df)}根 {df.index[0].date()}~{df.index[-1].date()} | "
              f"持有 {hold:+.1f}% | 60日线 {r60:+.1f}%（回撤{dd60:.1f}%，{t60}次，¥{f60:,.0f}）| "
              f"20日线 {r20:+.1f}%（回撤{dd20:.1f}%，{t20}次）")
