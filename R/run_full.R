# ==============================================================================
# FULL EXPERIMENT — full universe & sample; saves all results and figures
# ==============================================================================

sd_ <- tryCatch(dirname(sys.frame(1)$ofile), error = function(e) "R")
if (!nzchar(sd_)) sd_ <- "R"

source(file.path(sd_, "00_config.R"))
source(file.path(sd_, "01_data.R"))
source(file.path(sd_, "02_features.R"))
source(file.path(sd_, "03_feature_selection.R"))
source(file.path(sd_, "04_experiment.R"))
source(file.path(sd_, "05_evaluate.R"))
source(file.path(sd_, "06_plots.R"))

t0 <- Sys.time()
cat("\n================= FULL EXPERIMENT =================\n")

stocks <- download_universe(refresh = FALSE)
panel  <- build_panel(stocks)
saveRDS(panel, file.path(OUTPUT_DIR, "panel.rds"))

res <- run_experiment(panel, verbose = TRUE)
saveRDS(res, file.path(OUTPUT_DIR, "experiment.rds"))

# --- Tables -------------------------------------------------------------------
summary_dt <- summarise_methods(res$predictions)
tests_dt   <- paired_tests(res$predictions)
econ_dt    <- backtest_all(res$predictions)
fold_auc   <- per_fold_auc(res$predictions)
sel_freq   <- selection_frequency(res$selections)

fwrite(summary_dt, file.path(OUTPUT_DIR, "metrics_by_method.csv"))
fwrite(tests_dt,   file.path(OUTPUT_DIR, "paired_tests.csv"))
fwrite(econ_dt,    file.path(OUTPUT_DIR, "economic_backtest.csv"))
fwrite(sel_freq,   file.path(OUTPUT_DIR, "selection_frequency.csv"))

cat("\n--- Pooled out-of-sample metrics ---\n"); print(summary_dt)
cat("\n--- Paired Wilcoxon tests (ensemble vs others) ---\n"); print(tests_dt)
cat("\n--- Economic check (gross, descriptive) ---\n"); print(econ_dt)

# --- Figures ------------------------------------------------------------------
plot_auc_bar(summary_dt, file.path(OUTPUT_DIR, "fig1_auc_by_method.png"))
plot_auc_time(fold_auc,  file.path(OUTPUT_DIR, "fig2_auc_over_time.png"))
plot_selection_heatmap(sel_freq, file.path(OUTPUT_DIR, "fig3_selection_heatmap.png"))
plot_backtest(res$predictions,   file.path(OUTPUT_DIR, "fig4_backtest.png"))

cat(sprintf("\nFolds: %d | elapsed: %.1f min\n", res$n_folds,
            as.numeric(difftime(Sys.time(), t0, units = "mins"))))
cat("All outputs saved to: ", OUTPUT_DIR, "\n")
cat("================= DONE =================\n")
