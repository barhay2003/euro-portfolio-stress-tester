import os
import time
import pandas as pd
import yfinance as yf

CACHE_DIR = "data_cache"
CACHE_TTL_SECONDS = 86400  # 24 hours


def _detect_currency(ticker: str) -> str:
    """Infers trading currency from exchange suffix first, falling back to yfinance metadata."""
    upper = ticker.upper()
    if upper.endswith((".DE", ".HE", ".PA", ".AS", ".MI", ".MC")):
        return "EUR"
    if upper.endswith(".ST"):
        return "SEK"
    if upper.endswith(".OL"):
        return "NOK"
    if upper.endswith(".CO"):
        return "DKK"
    if upper.endswith(".L"):
        return "GBP"

    info = yf.Ticker(ticker).fast_info
    return getattr(info, "currency", "USD") or "USD"


def fetch_aligned_prices(
    tickers: list[str], period: str = "max", use_cache: bool = True
) -> pd.DataFrame:
    """Downloads prices, converts non-EUR assets to EUR, caches locally, and aligns dates."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_key = f"{'_'.join(t.replace('.', '_') for t in tickers)}_{period}.csv"
    cache_path = os.path.join(CACHE_DIR, cache_key)

    if use_cache and os.path.exists(cache_path):
        age = time.time() - os.path.getmtime(cache_path)
        if age < CACHE_TTL_SECONDS:
            cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            return cached

    raw = yf.download(tickers, period=period, auto_adjust=True, progress=False)["Close"]
    if isinstance(raw, pd.Series):
        raw = raw.to_frame(name=tickers[0])

    missing = [t for t in tickers if t not in raw.columns or raw[t].dropna().empty]
    if missing:
        raise ValueError(f"Failed to download valid data for: {missing}")

    prices = raw[tickers].ffill().copy()

    # Detect non-EUR currencies and convert each series into EUR
    currencies = {t: _detect_currency(t) for t in tickers}
    fx_needed = {ccy for ccy in currencies.values() if ccy != "EUR"}

    if fx_needed:
        fx_tickers = [f"EUR{ccy}=X" for ccy in fx_needed]
        fx_raw = yf.download(fx_tickers, period=period, auto_adjust=True, progress=False)["Close"]
        if isinstance(fx_raw, pd.Series):
            fx_raw = fx_raw.to_frame(name=fx_tickers[0])
        fx_raw = fx_raw.reindex(prices.index).ffill().bfill()

        for ticker, ccy in currencies.items():
            if ccy != "EUR":
                fx_col = f"EUR{ccy}=X"
                # EURXXX=X quotes how many units of XXX equal 1 EUR, so Price_EUR = Price_XXX / FX
                prices[ticker] = prices[ticker] / fx_raw[fx_col]

    aligned = prices.dropna()

    if use_cache:
        aligned.to_csv(cache_path)

    return aligned