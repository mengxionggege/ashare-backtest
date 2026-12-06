import vectorbt as vbt

from backtest_ashare import load

# 分段验证（样本内/样本外）：前半段用来"选参数"，后半段只看结果、不参与选择
# 目的：前面 20 vs 60、55 vs 70 都是在同一段 5 年数据上边看边选，有过拟合风险；
# 这里把 1210 根切成前后两半，指标在全序列上算（只用历史，无未来函数），
# 信号后移1日后，再分别在两段上跑组合。口径同前：复权价、¥100,000、佣金0.03%。不是买卖建议。


def signals(close):
    out = {}
    for p in (20, 60):
        ma = vbt.MA.run(close, p).ma
        out[f"MA{p}"] = ((close > ma) & (close.shift(1) <= ma.shift(1)),
                        (close < ma) & (close.shift(1) >= ma.shift(1)))
    trend = vbt.MA.run(close, 200).ma
    rsi = vbt.RSI.run(close, 14).rsi
    for lvl in (55, 70):
        out[f"TrendRSI{lvl}"] = ((close > trend) & (rsi < 35) & (rsi.shift(1) >= 35),
                                 (rsi > lvl) & (rsi.shift(1) <= lvl))
    return {k: (e.shift(1, fill_value=False), x.shift(1, fill_value=False))
            for k, (e, x) in out.items()}


def run_slice(close, entries, exits, start, end):
    c = close.iloc[start:end]
    pf = vbt.Portfolio.from_signals(c, entries.iloc[start:end], exits.iloc[start:end],
                                    fees=0.0003, init_cash=100000)
    s = pf.stats()
    return s["Total Return [%]"], s["Max Drawdown [%]"], int(s["Total Trades"])


if __name__ == "__main__":
    df = load()
    close = df["adjclose"]
    n = len(close)
    mid = n // 2
    print(f"全段 {n} 根 {df.index[0].date()} ~ {df.index[-1].date()}")
    print(f"前半（选参数段）: {df.index[0].date()} ~ {df.index[mid-1].date()}（{mid}根）")
    print(f"后半（只验证段）: {df.index[mid].date()} ~ {df.index[-1].date()}（{n-mid}根）")
    hold1 = (close.iloc[mid-1] / close.iloc[0] - 1) * 100
    hold2 = (close.iloc[-1] / close.iloc[mid] - 1) * 100
    print(f"持有: 前半 {hold1:+.1f}% | 后半 {hold2:+.1f}%")
    sig = signals(close)
    for name, (e, x) in sig.items():
        r1, d1, t1 = run_slice(close, e, x, 0, mid)
        r2, d2, t2 = run_slice(close, e, x, mid, n)
        print(f"{name}: 前半 {r1:+.1f}%（回撤{d1:.1f}%，{t1}次）| 后半 {r2:+.1f}%（回撤{d2:.1f}%，{t2}次）")
