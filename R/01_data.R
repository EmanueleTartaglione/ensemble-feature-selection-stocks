# ==============================================================================
# DATA ACQUISITION — daily OHLCV from Yahoo Finance, with on-disk cache
# ==============================================================================

source(file.path(dirname(sys.frame(1)$ofile), "00_config.R"))

fetch_one <- function(ticker, from = DATA_START, to = DATA_END) {
  tryCatch({
    px <- quantmod::getSymbols(ticker, src = "yahoo", from = from, to = to,
                               auto.assign = FALSE)
    colnames(px) <- c("Open", "High", "Low", "Close", "Volume", "Adjusted")
    px$Ticker <- ticker
    px
  }, error = function(e) {
    warning("Download failed for ", ticker, ": ", conditionMessage(e))
    NULL
  })
}

download_universe <- function(tickers = UNIVERSE, from = DATA_START,
                              to = DATA_END, refresh = FALSE,
                              cache_name = "universe.rds") {
  cache <- file.path(DATA_DIR, cache_name)
  if (file.exists(cache) && !refresh) {
    message("Loading cached price data: ", cache)
    return(readRDS(cache))
  }

  message("Downloading ", length(tickers), " tickers from Yahoo Finance…")
  out <- list()
  for (tk in tickers) {
    Sys.sleep(0.2)                       # be gentle with the public endpoint
    d <- fetch_one(tk, from, to)
    if (!is.null(d) && nrow(d) > WARMUP_DAYS) {
      out[[tk]] <- d
      message("  ok: ", tk, " (", nrow(d), " rows)")
    }
  }
  message("Downloaded ", length(out), " / ", length(tickers), " tickers")
  saveRDS(out, cache)
  out
}

fetch_benchmark <- function(from = DATA_START, to = DATA_END, refresh = FALSE) {
  cache <- file.path(DATA_DIR, "benchmark.rds")
  if (file.exists(cache) && !refresh) return(readRDS(cache))
  spy <- fetch_one(BENCHMARK, from, to)
  saveRDS(spy, cache)
  spy
}

message("Data module loaded.")
