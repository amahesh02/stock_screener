"""Candlestick patterns on the latest candles.
Returns (score 0-100, list of pattern names). 50 is neutral."""


def score(df):
    o = df["Open"].values
    h = df["High"].values
    l = df["Low"].values
    c = df["Close"].values

    rng = h[-1] - l[-1]
    if rng <= 0:
        return 50.0, []

    body = abs(c[-1] - o[-1])
    upper = h[-1] - max(o[-1], c[-1])
    lower = min(o[-1], c[-1]) - l[-1]
    green = c[-1] > o[-1]
    red = c[-1] < o[-1]

    prev_down = c[-2] < c[-7]   # trend before the last candle
    prev_up = c[-2] > c[-7]

    s, names = 50, []

    # Hammer (after a fall) / Shooting star (after a rise)
    if lower >= 0.6 * rng and body <= 0.3 * rng and upper <= 0.1 * rng and prev_down:
        s += 20; names.append("Hammer")
    if upper >= 0.6 * rng and body <= 0.3 * rng and lower <= 0.1 * rng and prev_up:
        s -= 20; names.append("Shooting Star")

    # Engulfing patterns
    if c[-2] < o[-2] and green and o[-1] <= c[-2] and c[-1] >= o[-2]:
        s += 25; names.append("Bullish Engulfing")
    if c[-2] > o[-2] and red and o[-1] >= c[-2] and c[-1] <= o[-2]:
        s -= 25; names.append("Bearish Engulfing")

    # Morning star / Evening star (3 candles)
    b3, b2 = abs(c[-3] - o[-3]), abs(c[-2] - o[-2])
    if c[-3] < o[-3] and b2 <= 0.3 * b3 and green and c[-1] > (o[-3] + c[-3]) / 2:
        s += 25; names.append("Morning Star")
    if c[-3] > o[-3] and b2 <= 0.3 * b3 and red and c[-1] < (o[-3] + c[-3]) / 2:
        s -= 25; names.append("Evening Star")

    # Strong full-bodied candle
    if body >= 0.7 * rng:
        if green:
            s += 10; names.append("Strong Green Candle")
        elif red:
            s -= 10; names.append("Strong Red Candle")

    if body <= 0.1 * rng:
        names.append("Doji")  # indecision, no score change

    return float(max(0, min(100, s))), names
