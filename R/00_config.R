# ==============================================================================
# CONFIGURATION — Ensemble Feature Selection for Stock-Return Prediction
# ==============================================================================
# Research question: does ENSEMBLE feature selection improve out-of-sample
# prediction of cross-sectional stock-return direction, relative to using all
# features or any single selection method?
#
# Experimental control: the classifier (XGBoost) is held FIXED across all
# configurations; only the feature set varies. Any performance difference is
# therefore attributable to feature selection alone.
# ==============================================================================

required_packages <- c(
  "quantmod", "TTR",                 # market data & technical indicators
  "xts", "zoo",                      # time series structures
  "randomForest", "xgboost", "glmnet",  # models / selection
  "pROC",                            # AUC
  "data.table", "dplyr", "tidyr", "purrr",
  "ggplot2", "gridExtra", "scales",
  "lubridate"
)

install_if_missing <- function(pkgs) {
  missing <- pkgs[!pkgs %in% installed.packages()[, "Package"]]
  if (length(missing) > 0) {
    message("Installing: ", paste(missing, collapse = ", "))
    install.packages(missing, repos = "https://cloud.r-project.org")
  }
  suppressPackageStartupMessages(
    invisible(lapply(pkgs, library, character.only = TRUE))
  )
}
install_if_missing(required_packages)

# ------------------------------------------------------------------------------
# Universe — approximate point-in-time S&P membership as of the BACKTEST START.
# Deliberately defined at the *start* of the sample (not today) and seeded with
# names that subsequently UNDERPERFORMED (GE, IBM, INTC, T, WBA, KHC, MMM, F,
# airlines, energy, retail, banks) to mitigate survivorship bias. This list is a
# documented approximation, not a true historical constituent file.
# ------------------------------------------------------------------------------
UNIVERSE <- c(
  # mega-cap tech / growth
  "AAPL","MSFT","AMZN","GOOGL","META","NVDA","ADBE","CRM","ORCL","CSCO",
  "INTC","IBM","QCOM","TXN","AMD","HPQ","MU",
  # financials (incl. laggards)
  "JPM","BAC","WFC","C","GS","MS","USB","PNC","COF","SCHW","AXP","BK",
  # health care
  "JNJ","PFE","MRK","ABBV","BMY","UNH","CVS","MDT","AMGN","GILD","BIIB",
  # consumer staples (incl. laggards)
  "PG","KO","PEP","WMT","COST","MO","PM","KHC","CL","GIS","K","WBA","KR",
  # consumer discretionary (incl. laggards)
  "HD","LOW","MCD","SBUX","NKE","TGT","F","GM","M","KSS","GPS","HBI",
  # industrials (incl. laggards)
  "BA","CAT","GE","MMM","HON","UPS","FDX","DE","EMR","LMT","RTX","DAL","AAL",
  # energy (cyclical laggards)
  "XOM","CVX","COP","SLB","OXY","HAL","MPC","PSX",
  # materials / telecom / utilities / real estate
  "DD","DOW","FCX","NEM","T","VZ","NEE","DUK","SO","AMT","SPG"
)

# ------------------------------------------------------------------------------
# Sample window
# ------------------------------------------------------------------------------
DATA_START <- as.Date("2017-06-01")   # extra year for 200-day feature warmup
DATA_END   <- as.Date("2025-06-01")
BENCHMARK  <- "SPY"

# ------------------------------------------------------------------------------
# Prediction problem
# ------------------------------------------------------------------------------
FWD_DAYS   <- 21     # forward horizon (~1 month) for the prediction target
EMBARGO    <- FWD_DAYS  # gap between train and test to remove label overlap

# ------------------------------------------------------------------------------
# Walk-forward experiment
# ------------------------------------------------------------------------------
WARMUP_DAYS    <- 252        # initial feature/training warmup before first test
REBAL_FREQ     <- 21         # make an out-of-sample prediction every ~month
MIN_TRAIN_ROWS <- 2000       # minimum training rows to fit a fold

# ------------------------------------------------------------------------------
# Feature selection
# ------------------------------------------------------------------------------
TOP_K        <- 15           # number of features each selector keeps
STABILITY_B  <- 25           # bootstrap resamples for stability selection

# ------------------------------------------------------------------------------
# Fixed classifier (XGBoost) — identical for every feature-selection config
# ------------------------------------------------------------------------------
XGB_PARAMS <- list(
  objective        = "binary:logistic",
  eval_metric      = "logloss",
  eta              = 0.05,
  max_depth        = 4,
  subsample        = 0.8,
  colsample_bytree = 0.8,
  min_child_weight = 10,
  gamma            = 0.1,
  lambda           = 1.0,
  alpha            = 0.5
)
XGB_NROUNDS <- 200
RF_NTREE    <- 300

# ------------------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------------------
BASE_DIR <- tryCatch({
  normalizePath(file.path(dirname(sys.frame(1)$ofile), ".."), mustWork = FALSE)
}, error = function(e) getwd())
if (!nzchar(BASE_DIR) || !dir.exists(BASE_DIR)) BASE_DIR <- getwd()

DATA_DIR   <- file.path(BASE_DIR, "data")
OUTPUT_DIR <- file.path(BASE_DIR, "output")
dir.create(DATA_DIR,   showWarnings = FALSE, recursive = TRUE)
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

set.seed(42)
message("Config loaded | universe: ", length(UNIVERSE), " tickers | ",
        DATA_START, " to ", DATA_END)
