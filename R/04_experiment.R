# ==============================================================================
# WALK-FORWARD EXPERIMENT — fixed classifier, varying feature-selection method
# ==============================================================================
# For each monthly out-of-sample date t:
#   * train on all rows whose label window closed at least EMBARGO days before t
#     (this removes the overlap between training labels and the test window —
#      a common and serious source of look-ahead bias in this kind of study);
#   * for each selection method, choose features on the TRAINING data only;
#   * fit the SAME XGBoost classifier on the selected features;
#   * predict the test cross-section and store probabilities vs realised labels.
# ==============================================================================

source(file.path(dirname(sys.frame(1)$ofile), "00_config.R"))
source(file.path(dirname(sys.frame(1)$ofile), "03_feature_selection.R"))

# --- Prepare a single train/test fold (impute, winsorise, standardise) --------

prep_fold <- function(train, test, feats) {
  Xtr <- as.matrix(train[, ..feats]); Xte <- as.matrix(test[, ..feats])

  # impute with training medians
  meds <- apply(Xtr, 2, median, na.rm = TRUE); meds[is.na(meds)] <- 0
  for (j in seq_along(feats)) {
    Xtr[is.na(Xtr[, j]), j] <- meds[j]
    Xte[is.na(Xte[, j]), j] <- meds[j]
  }
  # winsorise at training 1/99 percentiles
  for (j in seq_along(feats)) {
    q <- quantile(Xtr[, j], c(0.01, 0.99), na.rm = TRUE)
    Xtr[, j] <- pmin(pmax(Xtr[, j], q[1]), q[2])
    Xte[, j] <- pmin(pmax(Xte[, j], q[1]), q[2])
  }
  # standardise with training stats
  st  <- standardise_fit(Xtr)
  list(Xtr = standardise_apply(Xtr, st), Xte = standardise_apply(Xte, st),
       ytr = train$Label, yte = test$Label)
}

fit_predict_xgb <- function(Xtr, ytr, Xte) {
  dtr <- xgboost::xgb.DMatrix(Xtr, label = ytr)
  mod <- xgboost::xgb.train(XGB_PARAMS, dtr, nrounds = XGB_NROUNDS, verbose = 0)
  as.numeric(predict(mod, xgboost::xgb.DMatrix(Xte)))
}

# --- Main walk-forward loop ---------------------------------------------------

run_experiment <- function(panel, methods = names(SELECTORS),
                           rebal_freq = REBAL_FREQ, verbose = TRUE) {
  feats <- FEATURE_COLS()
  dates <- sort(unique(panel$Date))
  setkey(panel, Date)

  first_i  <- WARMUP_DAYS + 1
  test_idx <- seq(first_i, length(dates), by = rebal_freq)

  preds  <- vector("list", length(test_idx))
  sellog <- vector("list", length(test_idx))
  fold   <- 0

  for (i in test_idx) {
    t <- dates[i]
    cut <- dates[i - EMBARGO]                 # embargo: train labels must be closed
    train <- panel[Date <= cut]
    test  <- panel[Date == t]
    if (nrow(train) < MIN_TRAIN_ROWS || nrow(test) < 20) next
    fold <- fold + 1

    fp <- prep_fold(train, test, feats)
    fold_pred <- list()
    for (m in methods) {
      sel <- SELECTORS[[m]](fp$Xtr, fp$ytr, feats)
      prob <- fit_predict_xgb(fp$Xtr[, sel, drop = FALSE], fp$ytr,
                              fp$Xte[, sel, drop = FALSE])
      fold_pred[[m]] <- data.table(
        Date = t, Ticker = test$Ticker, Method = m,
        Prob = prob, Label = fp$yte, Fwd_Return = test$Fwd_Return)
      sellog[[length(sellog) + 1]] <- data.table(
        Date = t, Method = m, Feature = sel)
    }
    preds[[fold]] <- rbindlist(fold_pred)

    if (verbose) message(sprintf("  fold %d | %s | train=%d test=%d",
                                 fold, as.character(t), nrow(train), nrow(test)))
  }

  list(predictions = rbindlist(Filter(Negate(is.null), preds)),
       selections  = rbindlist(Filter(Negate(is.null), sellog)),
       n_folds     = fold)
}

message("Experiment module loaded.")
