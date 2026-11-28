"""Settings for the stock screener v2. Edit the values here."""
import os

# --- Telegram (get these from @BotFather and the getUpdates page) ---
# Either paste them here or set them as Windows environment variables.
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "9113374933:AAHLodAaThoemfypLXzP8kRKq9oG2SI1Dwc")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "1245298763")

# --- Data ---
HISTORY_PERIOD = "2y"       # daily history per stock (the model needs a lot)
MIN_HISTORY_DAYS = 250      # skip stocks with less history than this
BATCH_SIZE = 100            # stocks downloaded per request to Yahoo
MARKET_TICKERS = {"nifty": "^NSEI", "vix": "^INDIAVIX"}

# --- Filters ---
# Skip illiquid stocks: average daily traded value (price x volume) below this.
MIN_AVG_TURNOVER = 1e7      # Rs 1 crore

# --- Prediction model ---
USE_MODEL = True            # set False to skip the model (faster, scores only)
MODEL_TRAIN_MAX_STOCKS = 600   # train on the most liquid N stocks (speed)
TEST_FRACTION = 0.2         # latest 20% of dates are kept for the honest test

# --- Ranking ---
TOP_N = 10                  # how many stocks go in the final list
SHORTLIST = 30              # only the best 30 get the slow news + fundamentals check
WEIGHTS = {
    "model": 0.35,          # next-day probability of going up
    "trend": 0.15,
    "volume": 0.15,
    "candle": 0.10,
    "fundamentals": 0.15,
    "sentiment": 0.10,
}
