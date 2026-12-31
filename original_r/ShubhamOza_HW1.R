required_packages <- c("tidyquant", "tidyverse", "moments", "ggplot2",
                        "gridExtra", "scales", "lubridate", "zoo")

new_packages <- required_packages[!(required_packages %in% installed.packages()[, "Package"])]
if (length(new_packages) > 0) {
  install.packages(new_packages, repos = "https://cloud.r-project.org")
}

library(tidyquant)
library(tidyverse)
library(moments)
library(ggplot2)
library(gridExtra)
library(scales)
library(lubridate)
library(zoo)

set.seed(42)


stock_tickers <- c("AAPL", "MSFT", "NVDA", "JPM", "TSLA")
bench_ticker  <- "^GSPC"
tbill_ticker  <- "^IRX"
all_tickers   <- c(stock_tickers, bench_ticker, tbill_ticker)

start_date <- "2023-01-01"
end_date   <- "2025-12-31"

raw_price_data <- tq_get(
  x    = all_tickers,
  get  = "stock.prices",
  from = start_date,
  to   = end_date
)

price_wide <- raw_price_data %>%
  select(symbol, date, adjusted) %>%
  pivot_wider(names_from = symbol, values_from = adjusted) %>%
  arrange(date)

colnames(price_wide) <- c("date", "AAPL", "MSFT", "NVDA", "JPM", "TSLA", "SP500", "TBILL")

price_wide <- price_wide %>%
  drop_na()

cat("Clean merged dataset:", nrow(price_wide), "trading days\n")
cat("Date range          :", as.character(min(price_wide$date)),
    "to", as.character(max(price_wide$date)), "\n\n")

print(head(price_wide, 5))


log_returns_wide <- price_wide %>%
  mutate(across(c(AAPL, MSFT, NVDA, JPM, TSLA, SP500),
                ~ log(. / lag(.)),
                .names = "lr_{.col}")) %>%
  drop_na()

lr_cols   <- paste0("lr_", stock_tickers)
lr_matrix <- log_returns_wide %>%
  select(date, all_of(lr_cols))


cat("\n============================================================\n")
cat("QUESTION 1: Exploratory Data Analysis on Log Returns\n")
cat("============================================================\n\n")

lr_long <- lr_matrix %>%
  pivot_longer(cols = all_of(lr_cols), names_to = "ticker", values_to = "log_return") %>%
  mutate(ticker = gsub("lr_", "", ticker))

gg_lr_ts <- ggplot(lr_long, aes(x = date, y = log_return, color = ticker)) +
  geom_line(alpha = 0.7, linewidth = 0.4) +
  facet_wrap(~ ticker, ncol = 1, scales = "free_y") +
  labs(
    title    = "Daily Log Returns – All 5 Stocks (2023–2025)",
    subtitle = "Returns centred near zero; volatility clustering visible",
    x        = "Date",
    y        = "Log Return"
  ) +
  scale_x_date(date_breaks = "6 months", date_labels = "%b %Y") +
  theme_minimal(base_size = 11) +
  theme(
    legend.position = "none",
    strip.text      = element_text(face = "bold"),
    plot.title      = element_text(face = "bold", size = 14)
  )

print(gg_lr_ts)


cor_mat  <- cor(lr_matrix[, lr_cols], use = "complete.obs")
rownames(cor_mat) <- colnames(cor_mat) <- stock_tickers

cor_long <- as.data.frame(as.table(cor_mat)) %>%
  rename(Stock1 = Var1, Stock2 = Var2, Correlation = Freq)

gg_corr <- ggplot(cor_long, aes(x = Stock1, y = Stock2, fill = Correlation)) +
  geom_tile(color = "white") +
  geom_text(aes(label = round(Correlation, 2)), size = 4) +
  scale_fill_gradient2(
    low      = "#d73027",
    mid      = "#ffffbf",
    high     = "#1a9850",
    midpoint = 0,
    limits   = c(-1, 1)
  ) +
  labs(title = "Correlation Matrix of Log Returns", x = NULL, y = NULL, fill = "Corr") +
  theme_minimal(base_size = 12) +
  theme(
    axis.text  = element_text(face = "bold"),
    plot.title = element_text(face = "bold", size = 14)
  )

print(gg_corr)
print(round(cor_mat, 4))


gg_box <- ggplot(lr_long, aes(x = ticker, y = log_return, fill = ticker)) +
  geom_boxplot(outlier.size = 0.5, alpha = 0.8) +
  labs(
    title    = "Boxplot of Log Returns by Stock",
    subtitle = "Whiskers = 1.5 × IQR; dots = outliers",
    x        = "Stock",
    y        = "Daily Log Return"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position = "none",
    plot.title      = element_text(face = "bold", size = 14)
  )

print(gg_box)


rolling_vol <- lr_long %>%
  group_by(ticker) %>%
  arrange(date) %>%
  mutate(
    rolling_sd     = rollapply(log_return, width = 30, FUN = sd, fill = NA, align = "right"),
    annualised_vol = rolling_sd * sqrt(252)
  ) %>%
  ungroup()

gg_vol <- ggplot(rolling_vol, aes(x = date, y = annualised_vol, color = ticker)) +
  geom_line(alpha = 0.8, linewidth = 0.5) +
  facet_wrap(~ ticker, ncol = 1, scales = "free_y") +
  labs(
    title    = "30-Day Rolling Annualised Volatility",
    subtitle = "Rolling SD of log returns × √252",
    x        = "Date",
    y        = "Annualised Volatility"
  ) +
  scale_y_continuous(labels = percent_format(accuracy = 1)) +
  theme_minimal(base_size = 11) +
  theme(
    legend.position = "none",
    plot.title      = element_text(face = "bold", size = 14)
  )

print(gg_vol)


cat("\n============================================================\n")
cat("QUESTION 2: Summary Statistics of Log Returns\n")
cat("============================================================\n\n")

summary_stats <- lr_matrix %>%
  pivot_longer(cols = all_of(lr_cols), names_to = "ticker", values_to = "log_return") %>%
  mutate(ticker = gsub("lr_", "", ticker)) %>%
  group_by(ticker) %>%
  summarise(
    N        = n(),
    Mean     = mean(log_return,     na.rm = TRUE),
    Std_Dev  = sd(log_return,       na.rm = TRUE),
    Skewness = skewness(log_return, na.rm = TRUE),
    Kurtosis = kurtosis(log_return, na.rm = TRUE),
    Min      = min(log_return,      na.rm = TRUE),
    Max      = max(log_return,      na.rm = TRUE),
    .groups  = "drop"
  ) %>%
  mutate(
    Ann_Mean    = Mean    * 252,
    Ann_Std_Dev = Std_Dev * sqrt(252)
  ) %>%
  arrange(ticker)

print(
  summary_stats %>%
    select(ticker, N, Mean, Std_Dev, Skewness, Kurtosis, Min, Max) %>%
    mutate(across(where(is.numeric), ~ round(., 6)))
)

cat("\nAnnualised Mean Return & Volatility:\n")
print(
  summary_stats %>%
    select(ticker, Ann_Mean, Ann_Std_Dev) %>%
    mutate(across(where(is.numeric), ~ scales::percent(., accuracy = 0.01)))
)


cat("\n============================================================\n")
cat("QUESTION 3: Histograms of Log Returns + Normal Distribution Fit\n")
cat("============================================================\n\n")

plot_hist_normal <- function(ticker_name, returns_vec, stats_row) {
  mu    <- stats_row$Mean
  sigma <- stats_row$Std_Dev

  df        <- data.frame(log_return = returns_vec)
  x_range   <- seq(min(returns_vec) * 1.3, max(returns_vec) * 1.3, length.out = 400)
  normal_df <- data.frame(x = x_range, y_norm = dnorm(x_range, mean = mu, sd = sigma))

  ggplot(df, aes(x = log_return)) +
    geom_histogram(aes(y = after_stat(density)),
                   bins = 60, fill = "#4472C4", color = "white", alpha = 0.75) +
    geom_line(data = normal_df, aes(x = x, y = y_norm),
              color = "#C00000", linewidth = 1.2) +
    geom_vline(xintercept = mu, color = "#FF7F0E", linewidth = 0.8, linetype = "dashed") +
    annotate("text",
             x = Inf, y = Inf,
             label = paste0("μ = ", round(mu, 5), "\nσ = ", round(sigma, 5),
                            "\nSkew = ", round(stats_row$Skewness, 3),
                            "\nKurt = ", round(stats_row$Kurtosis, 3)),
             hjust = 1.1, vjust = 1.3, size = 3.2, family = "mono") +
    labs(
      title    = paste(ticker_name, "– Daily Log Returns"),
      subtitle = "Blue bars = empirical density | Red line = fitted Normal(μ, σ²)",
      x        = "Daily Log Return",
      y        = "Density"
    ) +
    theme_minimal(base_size = 11) +
    theme(
      plot.title    = element_text(face = "bold", size = 12),
      plot.subtitle = element_text(size = 9, color = "grey40")
    )
}

hist_plots <- list()

for (tkr in stock_tickers) {
  stats_row         <- summary_stats %>% filter(ticker == tkr)
  hist_plots[[tkr]] <- plot_hist_normal(tkr, lr_matrix[[paste0("lr_", tkr)]], stats_row)
  print(hist_plots[[tkr]])
}

grid.arrange(grobs = hist_plots, ncol = 2,
             top = "Log Return Histograms with Normal Distribution Fits")


cat("\n============================================================\n")
cat("QUESTION 4: Monte Carlo Simulation (GBM) – Next 30 Days\n")
cat("============================================================\n\n")

n_days <- 30
n_sims <- 500
dt     <- 1

last_date <- max(price_wide$date)
sim_dates <- seq.Date(last_date + 1, by = "day", length.out = n_days * 2)
sim_dates <- sim_dates[!weekdays(sim_dates) %in% c("Saturday", "Sunday")][1:n_days]

cat("Last historical date    :", as.character(last_date), "\n")
cat("Simulation period       :", as.character(sim_dates[1]),
    "to", as.character(sim_dates[n_days]), "\n")
cat("Number of paths per stock:", n_sims, "\n\n")

simulate_gbm <- function(S0, mu, sigma, n_days, n_sims, dt = 1) {
  drift          <- (mu - 0.5 * sigma^2) * dt
  vol_dt         <- sigma * sqrt(dt)
  Z              <- matrix(rnorm(n_sims * n_days), nrow = n_sims, ncol = n_days)
  log_increments <- drift + vol_dt * Z
  cumlog         <- t(apply(log_increments, 1, cumsum))
  price_paths    <- S0 * exp(cumlog)
  return(price_paths)
}

sim_results <- list()

for (tkr in stock_tickers) {
  S0    <- tail(price_wide[[tkr]], 1)
  mu    <- summary_stats %>% filter(ticker == tkr) %>% pull(Mean)
  sigma <- summary_stats %>% filter(ticker == tkr) %>% pull(Std_Dev)

  cat(sprintf("Stock: %-5s | Last Price: $%8.2f | μ_daily = %7.5f | σ_daily = %7.5f\n",
              tkr, S0, mu, sigma))

  sim_matrix       <- simulate_gbm(S0, mu, sigma, n_days, n_sims, dt)
  sim_df           <- as.data.frame(t(sim_matrix))
  colnames(sim_df) <- paste0("sim_", 1:n_sims)
  sim_df$date      <- sim_dates
  sim_df$ticker    <- tkr

  sim_results[[tkr]] <- list(
    S0         = S0,
    mu         = mu,
    sigma      = sigma,
    sim_matrix = sim_matrix,
    sim_df     = sim_df
  )
}

sim_summary <- data.frame()

for (tkr in stock_tickers) {
  res          <- sim_results[[tkr]]
  final_prices <- res$sim_matrix[, n_days]

  sim_summary <- rbind(sim_summary, data.frame(
    Ticker         = tkr,
    Last_Price     = round(res$S0, 2),
    Sim_Mean_P30   = round(mean(final_prices), 2),
    Sim_Median_P30 = round(median(final_prices), 2),
    Sim_5pct       = round(quantile(final_prices, 0.05), 2),
    Sim_95pct      = round(quantile(final_prices, 0.95), 2),
    Prob_Gain      = round(mean(final_prices > res$S0) * 100, 1)
  ))
}

cat("\nSimulated 30-Day Price Statistics (across", n_sims, "paths):\n")
print(sim_summary)


cat("\n============================================================\n")
cat("QUESTION 5: Historical Prices + Simulated Price Paths\n")
cat("============================================================\n\n")

plot_historical_simulated <- function(tkr, price_wide_df, sim_res, n_show = 100) {
  hist_df  <- price_wide_df %>%
    select(date, price = !!sym(tkr)) %>%
    mutate(type = "Historical")

  sim_mat  <- sim_res$sim_matrix
  show_idx <- sample(1:nrow(sim_mat), min(n_show, nrow(sim_mat)))

  sim_long <- as.data.frame(t(sim_mat[show_idx, ])) %>%
    mutate(date = sim_res$sim_df$date) %>%
    pivot_longer(cols = -date, names_to = "sim_id", values_to = "price")

  pct_df <- data.frame(
    date = sim_res$sim_df$date,
    p05  = apply(sim_mat, 2, quantile, 0.05),
    p25  = apply(sim_mat, 2, quantile, 0.25),
    p50  = apply(sim_mat, 2, quantile, 0.50),
    p75  = apply(sim_mat, 2, quantile, 0.75),
    p95  = apply(sim_mat, 2, quantile, 0.95)
  )

  ggplot() +
    geom_line(data = hist_df,
              aes(x = date, y = price),
              color = "#1F497D", linewidth = 0.9) +
    geom_line(data = sim_long,
              aes(x = date, y = price, group = sim_id),
              color = "grey70", linewidth = 0.2, alpha = 0.4) +
    geom_ribbon(data = pct_df,
                aes(x = date, ymin = p05, ymax = p95),
                fill = "#FFC000", alpha = 0.25) +
    geom_ribbon(data = pct_df,
                aes(x = date, ymin = p25, ymax = p75),
                fill = "#FFC000", alpha = 0.40) +
    geom_line(data = pct_df,
              aes(x = date, y = p50),
              color = "#C00000", linewidth = 1.1) +
    geom_vline(xintercept = as.numeric(max(hist_df$date)),
               color = "black", linetype = "dashed", linewidth = 0.6) +
    annotate("text", x = max(hist_df$date) - 30, y = Inf,
             label = "← Historical", vjust = 1.5, hjust = 1, size = 3, color = "#1F497D") +
    annotate("text", x = max(hist_df$date) + 5, y = Inf,
             label = "Simulated →",  vjust = 1.5, hjust = 0, size = 3, color = "#C00000") +
    labs(
      title    = paste(tkr, "– Historical Prices & 30-Day Monte Carlo Simulation"),
      subtitle = paste0(n_show, " GBM paths | Red = median | Yellow band = 50%/90% CI"),
      x        = "Date",
      y        = "Adjusted Close Price (USD)"
    ) +
    scale_y_continuous(labels = dollar_format(accuracy = 1)) +
    scale_x_date(date_breaks = "6 months", date_labels = "%b '%y") +
    theme_minimal(base_size = 11) +
    theme(
      plot.title    = element_text(face = "bold", size = 13),
      plot.subtitle = element_text(size = 9, color = "grey40")
    )
}

combo_plots <- list()

for (tkr in stock_tickers) {
  combo_plots[[tkr]] <- plot_historical_simulated(
    tkr           = tkr,
    price_wide_df = price_wide,
    sim_res       = sim_results[[tkr]],
    n_show        = 100
  )
  print(combo_plots[[tkr]])
}

grid.arrange(grobs = combo_plots, ncol = 2,
             top = "30-Day GBM Price Simulation: Historical vs. Projected")


cat("\n============================================================\n")
cat("FINAL SUMMARY\n")
cat("============================================================\n\n")

print(sim_summary)

cat("\nSummary Statistics (Daily Log Returns):\n")
print(
  summary_stats %>%
    select(ticker, N, Mean, Std_Dev, Skewness, Kurtosis, Ann_Mean, Ann_Std_Dev) %>%
    mutate(
      across(c(Mean, Std_Dev, Skewness, Kurtosis), ~ round(., 6)),
      Ann_Mean    = scales::percent(Ann_Mean,    accuracy = 0.01),
      Ann_Std_Dev = scales::percent(Ann_Std_Dev, accuracy = 0.01)
    )
)
