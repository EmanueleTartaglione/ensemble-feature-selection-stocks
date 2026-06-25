# ==============================================================================
# EVALUATION — classification metrics, significance tests, economic backtest
# ==============================================================================

source(file.path(dirname(sys.frame(1)$ofile), "00_config.R"))

# --- Scalar classification metrics -------------------------------------------

mcc <- function(y, yhat) {
  # counts cast to double — pooled cross-sections overflow 32-bit integers
  tp <- as.numeric(sum(yhat == 1 & y == 1)); tn <- as.numeric(sum(yhat == 0 & y == 0))
  fp <- as.numeric(sum(yhat == 1 & y == 0)); fn <- as.numeric(sum(yhat == 0 & y == 1))
  den <- sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
  if (den == 0) return(0)
  (tp * tn - fp * fn) / den
}

f1 <- function(y, yhat) {
  tp <- sum(yhat == 1 & y == 1); fp <- sum(yhat == 1 & y == 0)
  fn <- sum(yhat == 0 & y == 1)
  prec <- ifelse(tp + fp == 0, 0, tp / (tp + fp))
  rec  <- ifelse(tp + fn == 0, 0, tp / (tp + fn))
  if (prec + rec == 0) return(0)
  2 * prec * rec / (prec + rec)
}

metric_set <- function(prob, label) {
  yhat <- as.integer(prob > 0.5)
  auc <- tryCatch(as.numeric(pROC::auc(pROC::roc(label, prob, quiet = TRUE,
                                                 direction = "<"))),
                  error = function(e) NA_real_)
  data.table(AUC = auc, Accuracy = mean(yhat == label),
             F1 = f1(label, yhat), MCC = mcc(label, yhat))
}

# --- Pooled metrics per method (all out-of-sample predictions) ----------------

summarise_methods <- function(pred) {
  pred[, metric_set(Prob, Label), by = Method][order(-AUC)]
}

# --- Per-fold AUC (for paired significance tests) -----------------------------

per_fold_auc <- function(pred) {
  pred[, .(AUC = tryCatch(as.numeric(pROC::auc(pROC::roc(
    Label, Prob, quiet = TRUE, direction = "<"))), error = function(e) NA_real_)),
    by = .(Method, Date)]
}

# Paired tests: ensemble vs each other method across folds (Wilcoxon, paired).
paired_tests <- function(pred, ref = "ensemble") {
  fa <- per_fold_auc(pred)
  wide <- dcast(fa, Date ~ Method, value.var = "AUC")
  others <- setdiff(unique(fa$Method), ref)
  rbindlist(lapply(others, function(m) {
    d <- wide[!is.na(get(ref)) & !is.na(get(m))]
    if (nrow(d) < 5) return(NULL)
    wt <- suppressWarnings(wilcox.test(d[[ref]], d[[m]], paired = TRUE))
    data.table(Comparison = paste0(ref, " vs ", m),
               Mean_AUC_diff = mean(d[[ref]] - d[[m]]),
               Median_AUC_diff = median(d[[ref]] - d[[m]]),
               p_value = wt$p.value, N_folds = nrow(d))
  }))
}

# --- Selection stability: how often each feature is chosen, per method --------

selection_frequency <- function(selections) {
  tot <- selections[, .(n_folds = uniqueN(Date)), by = Method]
  fr  <- selections[, .(times = .N), by = .(Method, Feature)]
  fr  <- merge(fr, tot, by = "Method")
  fr[, freq := times / n_folds]
  fr[order(Method, -freq)]
}

# --- Secondary: simple economic backtest (HEAVILY caveated) -------------------
# Long the top-quintile probability names, short the bottom quintile, equal
# weight, rebalanced each test date (~monthly, approximately non-overlapping).
# This is an illustrative economic-significance check, NOT a tradeable strategy:
# it ignores costs, borrow, capacity, and the residual survivorship bias in the
# universe. Returns are descriptive only.

backtest_method <- function(pred, m, q = 0.2) {
  d <- pred[Method == m]
  fold_ret <- d[, {
    hi <- quantile(Prob, 1 - q, na.rm = TRUE)
    lo <- quantile(Prob, q, na.rm = TRUE)
    longs  <- Fwd_Return[Prob >= hi]
    shorts <- Fwd_Return[Prob <= lo]
    .(ret = mean(longs, na.rm = TRUE) - mean(shorts, na.rm = TRUE))
  }, by = Date][order(Date)]

  r <- fold_ret$ret
  periods_per_year <- 252 / REBAL_FREQ
  ann_ret <- mean(r, na.rm = TRUE) * periods_per_year
  ann_vol <- sd(r, na.rm = TRUE) * sqrt(periods_per_year)
  data.table(Method = m,
             Ann_Return = ann_ret,
             Ann_Vol = ann_vol,
             Sharpe = ifelse(ann_vol == 0, NA, ann_ret / ann_vol),
             Hit_Rate = mean(r > 0, na.rm = TRUE),
             N_periods = length(r))
}

backtest_all <- function(pred) {
  rbindlist(lapply(unique(pred$Method), function(m) backtest_method(pred, m)))[order(-Sharpe)]
}

message("Evaluation module loaded.")
