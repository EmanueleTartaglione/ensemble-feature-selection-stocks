# ==============================================================================
# FEATURE SELECTION METHODS
# ==============================================================================
# Each selector takes a standardised feature matrix X, binary label y, and the
# candidate feature names, and returns a character vector of SELECTED features.
# The downstream classifier is identical for every method, so differences in
# out-of-sample performance are attributable to the selected feature set alone.
#
# Methods:
#   none        — keep all features (baseline)
#   lasso       — L1-penalised logistic regression; keep top-k by |coefficient|
#   rf_imp      — random-forest permutation importance; keep top-k
#   univariate  — |point-biserial correlation| filter; keep top-k
#   ensemble    — rank-aggregation of lasso stability, RF importance and the
#                 univariate filter; keep top-k (the method under test)
# ==============================================================================

source(file.path(dirname(sys.frame(1)$ofile), "00_config.R"))

# Standardise columns using TRAINING statistics (returned for reuse on test).
standardise_fit <- function(X) {
  mu <- colMeans(X, na.rm = TRUE)
  sg <- apply(X, 2, sd, na.rm = TRUE)
  sg[sg == 0 | is.na(sg)] <- 1
  list(mu = mu, sg = sg)
}
standardise_apply <- function(X, st) {
  sweep(sweep(X, 2, st$mu, "-"), 2, st$sg, "/")
}

# --- Individual selectors -----------------------------------------------------

select_none <- function(X, y, feats, k = TOP_K) feats

select_lasso <- function(X, y, feats, k = TOP_K) {
  fit <- tryCatch(
    glmnet::cv.glmnet(X, y, family = "binomial", alpha = 1, nfolds = 5),
    error = function(e) NULL)
  if (is.null(fit)) return(head(feats, k))
  co <- as.numeric(coef(fit, s = "lambda.min"))[-1]   # drop intercept
  names(co) <- feats
  ord <- order(abs(co), decreasing = TRUE)
  sel <- feats[ord][abs(co[ord]) > 0]
  if (length(sel) == 0) sel <- feats[ord]
  head(sel, k)
}

select_rf <- function(X, y, feats, k = TOP_K) {
  # subsample rows for tractable importance estimation on large folds
  idx <- if (nrow(X) > 8000) sample(nrow(X), 8000) else seq_len(nrow(X))
  rf <- tryCatch(
    randomForest::randomForest(x = X[idx, , drop = FALSE],
                               y = as.factor(y[idx]),
                               ntree = RF_NTREE, importance = TRUE),
    error = function(e) NULL)
  if (is.null(rf)) return(head(feats, k))
  imp <- randomForest::importance(rf)[, "MeanDecreaseGini"]
  head(feats[order(imp, decreasing = TRUE)], k)
}

select_univariate <- function(X, y, feats, k = TOP_K) {
  # point-biserial correlation between each feature and the binary label
  cors <- abs(apply(X, 2, function(col) {
    s <- suppressWarnings(cor(col, y, use = "complete.obs"))
    if (is.na(s)) 0 else s
  }))
  head(feats[order(cors, decreasing = TRUE)], k)
}

# Stability selection: bootstrap the training rows, run lasso each time, and
# record how often each feature is retained. Frequently-retained features are
# robust to resampling noise.
stability_scores <- function(X, y, feats, B = STABILITY_B) {
  cnt <- setNames(numeric(length(feats)), feats)
  n <- nrow(X)
  for (b in seq_len(B)) {
    bi <- sample(n, n, replace = TRUE)
    fit <- tryCatch(
      glmnet::glmnet(X[bi, , drop = FALSE], y[bi], family = "binomial",
                     alpha = 1),
      error = function(e) NULL)
    if (is.null(fit)) next
    # mid-path lambda → moderate sparsity
    lam <- fit$lambda[max(1, floor(length(fit$lambda) / 2))]
    co  <- as.numeric(coef(fit, s = lam))[-1]
    cnt[which(co != 0)] <- cnt[which(co != 0)] + 1
  }
  cnt / B
}

# --- Ensemble selector: rank-aggregation across three signals -----------------

select_ensemble <- function(X, y, feats, k = TOP_K) {
  # 1) lasso stability frequency
  stab <- stability_scores(X, y, feats)

  # 2) RF Gini importance
  idx <- if (nrow(X) > 8000) sample(nrow(X), 8000) else seq_len(nrow(X))
  rf <- tryCatch(
    randomForest::randomForest(x = X[idx, , drop = FALSE],
                               y = as.factor(y[idx]),
                               ntree = RF_NTREE),
    error = function(e) NULL)
  rf_imp <- if (is.null(rf)) setNames(rep(0, length(feats)), feats) else
    randomForest::importance(rf)[, "MeanDecreaseGini"]

  # 3) univariate |correlation|
  uni <- abs(apply(X, 2, function(col) {
    s <- suppressWarnings(cor(col, y, use = "complete.obs")); if (is.na(s)) 0 else s
  }))

  # Convert each signal to a rank in [0,1] (higher = better) and average.
  to_rank <- function(v) { r <- rank(v, ties.method = "average"); r / length(r) }
  agg <- (to_rank(stab[feats]) + to_rank(rf_imp[feats]) + to_rank(uni[feats])) / 3
  head(feats[order(agg, decreasing = TRUE)], k)
}

SELECTORS <- list(
  none       = select_none,
  lasso      = select_lasso,
  rf_imp     = select_rf,
  univariate = select_univariate,
  ensemble   = select_ensemble
)

message("Feature-selection module loaded.")
