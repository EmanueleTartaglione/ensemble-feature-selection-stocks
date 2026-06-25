# ==============================================================================
# PLOTS — figures for the paper
# ==============================================================================

source(file.path(dirname(sys.frame(1)$ofile), "00_config.R"))

theme_paper <- function() {
  theme_minimal(base_size = 11) +
    theme(plot.title = element_text(face = "bold", size = 12),
          plot.subtitle = element_text(color = "grey40", size = 9),
          legend.position = "bottom", legend.title = element_blank(),
          panel.grid.minor = element_blank())
}

METHOD_ORDER <- c("none","univariate","lasso","rf_imp","ensemble")
METHOD_LABS  <- c(none="All features", univariate="Univariate",
                  lasso="Lasso", rf_imp="RF importance", ensemble="Ensemble")
method_factor <- function(x) factor(METHOD_LABS[x],
                                    levels = METHOD_LABS[METHOD_ORDER])

# 1) Out-of-sample AUC by method ----------------------------------------------
plot_auc_bar <- function(summary_dt, out) {
  d <- copy(summary_dt); d[, M := method_factor(Method)]
  p <- ggplot(d, aes(M, AUC, fill = M)) +
    geom_col(width = 0.65, show.legend = FALSE, alpha = 0.9) +
    geom_hline(yintercept = 0.5, linetype = "dashed", colour = "grey50") +
    geom_text(aes(label = sprintf("%.4f", AUC)), vjust = -0.5, size = 3.2) +
    coord_cartesian(ylim = c(min(d$AUC) - 0.006, max(d$AUC) + 0.006)) +
    labs(title = "Out-of-sample AUC by feature-selection method",
         subtitle = "Pooled across all walk-forward folds; 0.5 = random",
         x = NULL, y = "AUC") + theme_paper()
  ggsave(out, p, width = 8, height = 5, dpi = 150); p
}

# 2) Rolling per-fold AUC over time -------------------------------------------
plot_auc_time <- function(fold_auc, out) {
  d <- fold_auc[Method %in% c("none","ensemble")]
  d[, M := method_factor(Method)]
  p <- ggplot(d, aes(Date, AUC, colour = M)) +
    geom_hline(yintercept = 0.5, linetype = "dashed", colour = "grey60") +
    geom_line(alpha = 0.4) +
    geom_smooth(se = FALSE, span = 0.4, linewidth = 1) +
    scale_colour_manual(values = c("All features" = "#b0413e",
                                   "Ensemble" = "#1a5276")) +
    labs(title = "Per-fold out-of-sample AUC over time",
         subtitle = "Ensemble selection vs. using all features",
         x = NULL, y = "Fold AUC") + theme_paper()
  ggsave(out, p, width = 9, height = 5, dpi = 150); p
}

# 3) Feature-selection frequency heatmap --------------------------------------
plot_selection_heatmap <- function(sel_freq, out) {
  d <- sel_freq[Method != "none"]
  d[, M := method_factor(Method)]
  ord <- d[, .(s = mean(freq)), by = Feature][order(s)]$Feature
  d[, Feature := factor(Feature, levels = ord)]
  p <- ggplot(d, aes(M, Feature, fill = freq)) +
    geom_tile(colour = "white", linewidth = 0.3) +
    scale_fill_gradient(low = "white", high = "#1a5276",
                        labels = scales::percent, name = "Selected") +
    labs(title = "How often each feature is selected",
         subtitle = "Fraction of walk-forward folds in which a feature is chosen",
         x = NULL, y = NULL) + theme_paper() +
    theme(legend.position = "right",
          axis.text.y = element_text(size = 7))
  ggsave(out, p, width = 8, height = 8, dpi = 150); p
}

# 4) Economic backtest cumulative return (secondary, caveated) ----------------
plot_backtest <- function(pred, out, q = 0.2) {
  cum <- rbindlist(lapply(unique(pred$Method), function(m) {
    d <- pred[Method == m]
    fr <- d[, {
      hi <- quantile(Prob, 1 - q, na.rm = TRUE); lo <- quantile(Prob, q, na.rm = TRUE)
      .(ret = mean(Fwd_Return[Prob >= hi], na.rm = TRUE) -
              mean(Fwd_Return[Prob <= lo], na.rm = TRUE))
    }, by = Date][order(Date)]
    fr[, `:=`(Method = m, CumLog = cumsum(ret))]
    fr
  }))
  cum[, M := method_factor(Method)]
  p <- ggplot(cum, aes(Date, CumLog, colour = M)) +
    geom_hline(yintercept = 0, colour = "grey60") +
    geom_line(linewidth = 0.8) +
    labs(title = "Illustrative long/short cumulative log return",
         subtitle = "Secondary economic check — gross of costs; descriptive only",
         x = NULL, y = "Cumulative log return") + theme_paper()
  ggsave(out, p, width = 9, height = 5, dpi = 150); p
}

message("Plots module loaded.")
