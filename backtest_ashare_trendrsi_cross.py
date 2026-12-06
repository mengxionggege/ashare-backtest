import json

import pandas as pd
import requests
import vectorbt as vbt

# 趋势过滤+RSI 跨标的验证：把 510300 上最好的防御规则（+14.7%，回撤 6.1%）换 5 个宽基ETF 同口径重测
# 规则与 backtest_ashare.py 策略3 完全一致：200日线之上 + RSI(14) 跌破35 买入，RSI 升破55 卖出
# 口径与 backtest_ashare_ma60_cross.py 一致：Yahoo 日线近5年、复权价、信号后移1日、初始 ¥100,000、佣金0.03%估算、未建模100股一手
# 目的：60日线跨标的已证不稳（赢持有4输1），看防御规则跨标的是否更稳。不是买卖建议。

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


def pf_run(close, entries, exits):
    entries = entries.shift(1, fill_value=False)
    exits = exits.shift(1, fill_value=False)
    pf = vbt.Portfolio.from_signals(close, entries, exits, fees=0.0003, init_cash=100000)
    s = pf.stats()
    return s["Total Return [%]"], s["Max Drawdown [%]"], int(s["Total Trades"]), pf.final_value()


def trend_rsi(close):
    trend = vbt.MA.run(close, 200).ma
    rsi = vbt.RSI.run(close, 14).rsi
    entries = (close > trend) & (rsi < 35) & (rsi.shift(1) >= 35)
    exits = (rsi > 55) & (rsi.shift(1) <= 55)
    return pf_run(close, entries, exits)


def ma60(close):
    ma = vbt.MA.run(close, 60).ma
    entries = (close > ma) & (close.shift(1) <= ma.shift(1))
    exits = (close < ma) & (close.shift(1) >= ma.shift(1))
    return pf_run(close, entries, exits)


if __name__ == "__main__":
    for symbol, name in SYMBOLS:
        try:
            df = load(symbol)
        except Exception as e:
            print(f"{name} {symbol}: 拉取失败 {type(e).__name__} {e}")
            continue
        close = df["adjclose"]
        hold = (close.iloc[-1] / close.iloc[0] - 1) * 100
        rt, ddt, tt, ft = trend_rsi(close)
        r60, dd60, t60, f60 = ma60(close)
        print(f"{name} {symbol}: {len(df)}根 {df.index[0].date()}~{df.index[-1].date()} | "
              f"持有 {hold:+.1f}% | 趋势+RSI {rt:+.1f}%（回撤{ddt:.1f}%，{tt}次，¥{ft:,.0f}）| "
              f"60日线 {r60:+.1f}%（回撤{dd60:.1f}%，{t60}次）")
