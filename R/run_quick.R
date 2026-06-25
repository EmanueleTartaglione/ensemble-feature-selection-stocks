# ==============================================================================
# QUICK TEST — validate the full pipeline on a small universe before the run
# ==============================================================================

sd_ <- tryCatch(dirname(sys.frame(1)$ofile), error = function(e) "R")
if (!nzchar(sd_)) sd_ <- "R"

# Source ALL modules first. Each module re-sources 00_config.R, so any overrides
# must be applied AFTER all sources (and are read at function-call time).
source(file.path(sd_, "00_config.R"))
source(file.path(sd_, "01_data.R"))
source(file.path(sd_, "02_features.R"))
source(file.path(sd_, "03_feature_selection.R"))
source(file.path(sd_, "04_experiment.R"))
source(file.path(sd_, "05_evaluate.R"))

# Shrink everything for a fast smoke test (applied after sourcing)
UNIVERSE       <<- c("AAPL","MSFT","JPM","XOM","GE","PFE","WMT","HD","BA","INTC",
                     "T","KO","CAT","DIS","CVX","MRK","C","BAC","CSCO","ORCL",
                     "PEP","NKE","MCD","UPS","LMT")  # 25 >= cross-section floor
WARMUP_DAYS    <<- 252
REBAL_FREQ     <<- 63        # quarterly -> few folds
STABILITY_B    <<- 8
RF_NTREE       <<- 100
XGB_NROUNDS    <<- 80
MIN_TRAIN_ROWS <<- 500

cat("\n=== QUICK TEST ===\n")
stocks <- download_universe(refresh = FALSE, cache_name = "universe_quick.rds")
panel  <- build_panel(stocks)
res    <- run_experiment(panel, verbose = TRUE)

cat("\n--- Pooled metrics ---\n")
print(summarise_methods(res$predictions))
cat("\n--- Paired tests (ensemble vs others) ---\n")
print(paired_tests(res$predictions))
cat("\n--- Economic check ---\n")
print(backtest_all(res$predictions))
cat("\nFolds completed: ", res$n_folds, "\n")
cat("=== QUICK TEST DONE ===\n")
