"""Runs the whole pipeline: download -> model -> analyse -> rank -> Excel -> Telegram.
Run it after the market closes (evening) so today's candle is complete."""
import datetime
import os
import traceback

import config
import data_fetch
import ranking
import telegram_send

BASE = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(BASE, "run_log.txt")
RESULTS_DIR = os.path.join(BASE, "results")


def log(msg):
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_model(data):
    """Train, test honestly, and predict. Returns (probabilities, metrics)."""
    import predict_module
    market = data_fetch.fetch_market()
    log(f"Market data: {list(market.columns)}")
    ds = predict_module.build_dataset(data, market)
    log(f"Model dataset rows: {len(ds):,}")
    metrics = predict_module.evaluate(ds)
    report = predict_module.format_report(metrics)
    print("\n" + report + "\n")
    path = os.path.join(RESULTS_DIR, f"model_report_{datetime.date.today():%Y-%m-%d}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    log(f"Model test accuracy {metrics['accuracy'] * 100:.1f}%, AUC {metrics['auc']:.3f}; saved {path}")
    model = predict_module.train_final(ds)
    return predict_module.predict_latest(model, data, market), metrics


def main():
    log("Run started")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    symbols = data_fetch.load_universe()
    log(f"Stocks in universe: {len(symbols)}")

    data = data_fetch.fetch_prices(symbols)
    log(f"Price data received for: {len(data)}")

    probs, metrics = {}, None
    if config.USE_MODEL:
        try:
            probs, metrics = run_model(data)
            log(f"Predictions made for: {len(probs)}")
        except Exception:
            log("Model step failed, continuing without it:\n" + traceback.format_exc())

    top = ranking.build_ranking(data, probs)
    if top.empty:
        log("No results (no data or everything filtered out)")
        return

    path = os.path.join(RESULTS_DIR, f"screener_results_{datetime.date.today():%Y-%m-%d}.xlsx")
    top.to_excel(path, index=False)
    log(f"Saved {path}")

    report = telegram_send.format_report(top, metrics)
    print("\n" + report + "\n")
    log("Telegram sent" if telegram_send.send_message(report) else "Telegram NOT sent")
    log("Run finished")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("CRASHED:\n" + traceback.format_exc())
