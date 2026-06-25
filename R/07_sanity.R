# ==============================================================================
# SANITY CHECK — can the fixed classifier fit signal IN-SAMPLE?
# ==============================================================================
# A near-0.5 out-of-sample AUC could mean either (a) there is no generalisable
# signal, or (b) the pipeline is broken. To distinguish the two we fit the SAME
# classifier on each training fold and measure AUC on the training rows
# (in-sample) versus the held-out test date (out-of-sample). A large in-sample
# AUC with ~0.5 out-of-sample is the signature of overfitting / no generalisable
# edge — i.e. a genuine negative result, not a broken pipeline.
# ==============================================================================

sd_ <- tryCatch(dirname(sys.frame(1)$ofile), error = function(e) "R")
if (!nzchar(sd_)) sd_ <- "R"
source(file.path(sd_, "00_config.R"))
source(file.path(sd_, "02_features.R"))
source(file.path(sd_, "03_feature_selection.R"))
source(file.path(sd_, "04_experiment.R"))
source(file.path(sd_, "05_evaluate.R"))

panel <- readRDS(file.path(OUTPUT_DIR, "panel.rds"))
feats <- FEATURE_COLS()
dates <- sort(unique(panel$Date))
setkey(panel, Date)

# sample 8 evenly-spaced folds across the out-of-sample period
idx_all <- seq(WARMUP_DAYS + 1, length(dates), by = REBAL_FREQ)
idx_use <- round(seq(1, length(idx_all), length.out = 8))
rows <- list()

for (j in idx_use) {
  i <- idx_all[j]; t <- dates[i]; cut <- dates[i - EMBARGO]
  train <- panel[Date <= cut]; test <- panel[Date == t]
  if (nrow(train) < MIN_TRAIN_ROWS || nrow(test) < 20) next
  fp  <- prep_fold(train, test, feats)
  dtr <- xgboost::xgb.DMatrix(fp$Xtr, label = fp$ytr)
  mod <- xgboost::xgb.train(XGB_PARAMS, dtr, nrounds = XGB_NROUNDS, verbose = 0)
  ins <- as.numeric(predict(mod, xgboost::xgb.DMatrix(fp$Xtr)))   # in-sample
  oos <- as.numeric(predict(mod, xgboost::xgb.DMatrix(fp$Xte)))   # out-of-sample
  auc <- function(y, p) as.numeric(pROC::auc(pROC::roc(y, p, quiet = TRUE, direction = "<")))
  rows[[length(rows) + 1]] <- data.table(
    Date = t, InSample_AUC = auc(fp$ytr, ins), OutSample_AUC = auc(fp$yte, oos))
  message(sprintf("  %s | in-sample AUC %.3f | out-of-sample AUC %.3f",
                  as.character(t), tail(rows,1)[[1]]$InSample_AUC,
                  tail(rows,1)[[1]]$OutSample_AUC))
}

san <- rbindlist(rows)
summary_row <- data.table(Date = as.Date(NA),
                          InSample_AUC = mean(san$InSample_AUC),
                          OutSample_AUC = mean(san$OutSample_AUC))
fwrite(rbind(san, summary_row), file.path(OUTPUT_DIR, "sanity_check.csv"))
cat("\nMean in-sample AUC:    ", round(mean(san$InSample_AUC), 3), "\n")
cat("Mean out-of-sample AUC:", round(mean(san$OutSample_AUC), 3), "\n")
