# ==============================================================================
# FEATURE ENGINEERING — technical & statistical features + cross-sectional label
# ==============================================================================
# All features are normalised / scale-free so they are comparable across stocks
# and over time (no raw price levels enter the model). The prediction target is
# CROSS-SECTIONAL: will a stock beat the universe median forward return? This is
# market-neutral and isolates relative stock-picking, where feature selection
# is most likely to add value.
# ==============================================================================

source(file.path(dirname(sys.frame(1)$ofile), "00_config.R"))

# --- Per-ticker feature construction -----------------------------------------

build_ticker_features <- function(ohlcv, ticker) {
  adj <- as.numeric(ohlcv$Adjusted)
  hi  <- as.numeric(ohlcv$High)
  lo  <- as.numeric(ohlcv$Low)
  vol <- as.numeric(ohlcv$Volume)
  n   <- length(adj)
  if (n < WARMUP_DAYS) return(NULL)

  f <- data.table(Date = index(ohlcv), Ticker = ticker)

  # --- Trend / moving-average relationships (scale-free) ----------------------
  sma50  <- SMA(adj, 50);  sma200 <- SMA(adj, 200)
  f$Price_vs_SMA50  <- (adj - sma50)  / sma50
  f$Price_vs_SMA200 <- (adj - sma200) / sma200
  f$SMA50_vs_SMA200 <- (sma50 - sma200) / sma200

  macd <- MACD(adj, 12, 26, 9)
  f$MACD      <- macd[, "macd"]
  f$MACD_Hist <- macd[, "macd"] - macd[, "signal"]

  # --- Momentum oscillators ---------------------------------------------------
  f$RSI_14 <- RSI(adj, 14)
  f$RSI_7  <- RSI(adj, 7)
  bb <- BBands(HLC(ohlcv), 20, sd = 2)
  f$BB_pctB  <- bb[, "pctB"]
  f$BB_width <- (bb[, "up"] - bb[, "dn"]) / bb[, "mavg"]
  st <- stoch(HLC(ohlcv), 14, 3, 3)
  f$Stoch_K <- st[, "fastK"]
  f$Stoch_D <- st[, "fastD"]
  adx <- ADX(HLC(ohlcv), 14)
  f$ADX    <- adx[, "ADX"]
  f$DI_dif <- adx[, "DIp"] - adx[, "DIn"]
  f$CCI_20 <- CCI(HLC(ohlcv), 20)
  f$WPR_14 <- WPR(HLC(ohlcv), 14)

  # --- Volatility -------------------------------------------------------------
  atr <- ATR(HLC(ohlcv), 14)
  f$ATR_pct <- atr[, "atr"] / adj

  # --- Volume -----------------------------------------------------------------
  f$Volume_Ratio <- vol / SMA(vol, 20)

  # --- Multi-horizon returns --------------------------------------------------
  lr <- c(NA, diff(log(adj)))
  f$Ret_1d  <- lr
  f$Ret_5d  <- c(rep(NA, 5),  diff(log(adj), 5))
  f$Ret_21d <- c(rep(NA, 21), diff(log(adj), 21))
  f$Ret_63d <- c(rep(NA, 63), diff(log(adj), 63))

  # --- Realised volatility & regime -------------------------------------------
  f$RVol_21 <- runSD(lr, 21) * sqrt(252)
  f$RVol_63 <- runSD(lr, 63) * sqrt(252)
  f$Vol_Ratio <- f$RVol_21 / f$RVol_63

  # --- Higher moments & path shape (rolling 63d) ------------------------------
  f$Skew_63 <- rollapply(lr, 63, function(x){x<-na.omit(x); if(length(x)<10) NA else mean((x-mean(x))^3)/sd(x)^3}, fill = NA, align = "right")
  f$Kurt_63 <- rollapply(lr, 63, function(x){x<-na.omit(x); if(length(x)<10) NA else mean((x-mean(x))^4)/sd(x)^4}, fill = NA, align = "right")
  f$ZScore_50 <- rollapply(adj, 50, function(x) (tail(x,1)-mean(x))/sd(x), fill = NA, align = "right")
  f$MaxDD_63  <- rollapply(adj, 63, function(x){cm<-cummax(x); min((x-cm)/cm)}, fill = NA, align = "right")

  # --- Forward return (used only to build the label downstream) ---------------
  fwd <- c(diff(log(adj), FWD_DAYS), rep(NA, FWD_DAYS))
  fwd[(n - FWD_DAYS + 1):n] <- NA
  f$Fwd_Return <- fwd

  f
}

FEATURE_COLS <- function() c(
  "Price_vs_SMA50","Price_vs_SMA200","SMA50_vs_SMA200","MACD","MACD_Hist",
  "RSI_14","RSI_7","BB_pctB","BB_width","Stoch_K","Stoch_D","ADX","DI_dif",
  "CCI_20","WPR_14","ATR_pct","Volume_Ratio","Ret_1d","Ret_5d","Ret_21d",
  "Ret_63d","RVol_21","RVol_63","Vol_Ratio","Skew_63","Kurt_63","ZScore_50",
  "MaxDD_63"
)

# --- Build the full panel and the cross-sectional label ----------------------

build_panel <- function(stock_list) {
  message("Building features for ", length(stock_list), " tickers…")
  feats <- purrr::imap(stock_list, function(d, tk) {
    tryCatch(build_ticker_features(d, tk), error = function(e) NULL)
  })
  panel <- rbindlist(Filter(Negate(is.null), feats), fill = TRUE)

  # Cross-sectional label: 1 if forward return beats the day's universe median
  panel <- panel[!is.na(Fwd_Return)]
  panel[, Med_Fwd := median(Fwd_Return, na.rm = TRUE), by = Date]
  panel[, Label := as.integer(Fwd_Return > Med_Fwd)]

  # Keep only days with a meaningful cross-section
  panel[, N_xs := .N, by = Date]
  panel <- panel[N_xs >= 20]

  message("Panel: ", nrow(panel), " rows | ",
          length(unique(panel$Ticker)), " tickers | ",
          length(unique(panel$Date)), " dates")
  panel[order(Date, Ticker)]
}

message("Feature module loaded.")
