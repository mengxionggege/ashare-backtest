import vectorbt as vbt

from backtest_ashare_trendrsi_cross import SYMBOLS, load, pf_run

# 趋势过滤+RSI 卖出改宽：RSI 升破 70 才卖（原版 55），其余完全同口径
# 买入不变：200日线之上 + RSI(14) 跌破35；口径：近5年1210根、复权价、信号后移1日、¥100,000、佣金0.03%
# 目的：测踏空能不能改善（创业板原版 -10.4%）。不是买卖建议。


def trend_rsi_exit(close, exit_level):
    trend = vbt.MA.run(close, 200).ma
    rsi = vbt.RSI.run(close, 14).rsi
    entries = (close > trend) & (rsi < 35) & (rsi.shift(1) >= 35)
    exits = (rsi > exit_level) & (rsi.shift(1) <= exit_level)
    return pf_run(close, entries, exits)


if __name__ == "__main__":
    for symbol, name in SYMBOLS:
        df = load(symbol)
        close = df["adjclose"]
        hold = (close.iloc[-1] / close.iloc[0] - 1) * 100
        r55, dd55, t55, f55 = trend_rsi_exit(close, 55)
        r70, dd70, t70, f70 = trend_rsi_exit(close, 70)
        print(f"{name} {symbol}: {len(df)}根 {df.index[0].date()}~{df.index[-1].date()} | "
              f"持有 {hold:+.1f}% | 55卖 {r55:+.1f}%（回撤{dd55:.1f}%，{t55}次，¥{f55:,.0f}）| "
              f"70卖 {r70:+.1f}%（回撤{dd70:.1f}%，{t70}次，¥{f70:,.0f}）")
