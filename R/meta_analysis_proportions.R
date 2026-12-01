#!/usr/bin/env Rscript
## ============================================================================
## Meta-analysis of single-arm proportions (R version)
##
## Purpose
##   Pool event proportions from single-arm studies (for example complication
##   rates from case series) in two ways:
##
##   1. pool_proportions_glmm(): a binomial-normal generalised linear mixed
##      model (GLMM) on the logit scale, fitted by maximum likelihood with
##      metafor::rma.glmm(measure = "PLO"). This is the same model fitted by
##      the Python function glmm_logit() in python/subgroup_analysis.py,
##      which integrates the random effect with 200-point Gauss-Hermite
##      quadrature. metafor uses its own quadrature/Laplace approximation,
##      so the two implementations agree closely but may differ in the third
##      or fourth decimal. This R version was written from the same model
##      definition (binomial likelihood, normal random effect on the logit
##      scale, ML estimation); it is not a line-by-line translation.
##
##   2. pool_proportions_reml(): the two-stage alternative. Study proportions
##      are logit-transformed (metafor measure "PLO", with metafor's default
##      continuity handling for zero cells) and pooled with a random-effects
##      REML model, with an optional modified Knapp-Hartung interval.
##
##   wilson_interval() gives the Wilson score interval for one proportion.
##
## Inputs
##   events: numeric vector of event counts, one per study.
##   totals: numeric vector of denominators, one per study.
##   slab:   optional study labels.
##
## Outputs
##   A list with k, total events and denominator, the pooled proportion with
##   95% CI on the proportion scale, tau^2, I^2, and (for the REML version)
##   the modified Knapp-Hartung scaling factor q.
##
## Requirements: R with the metafor package.
## ============================================================================

suppressPackageStartupMessages(library(metafor))

## Wilson score interval for a single binomial proportion.
wilson_interval <- function(x, n, level = 0.95) {
  if (n == 0) return(c(p = 0, lo = 0, hi = 1))
  z <- qnorm(1 - (1 - level) / 2)
  p <- x / n
  d <- 1 + z^2 / n
  centre <- (p + z^2 / (2 * n)) / d
  half <- z * sqrt(p * (1 - p) / n + z^2 / (4 * n^2)) / d
  c(p = p, lo = max(0, centre - half), hi = min(1, centre + half))
}

## Binomial-normal GLMM pooling of proportions (logit link, ML fit).
## Returns pooled results back-transformed to the proportion scale.
pool_proportions_glmm <- function(events, totals, slab = NULL) {
  if (is.null(slab)) slab <- paste("Study", seq_along(events))
  fit <- rma.glmm(measure = "PLO", xi = events, ni = totals, slab = slab,
                  model = "UM.RS")  # random-effects (mixed-effects) GLMM
  pred <- predict(fit, transf = transf.ilogit)
  list(k = fit$k, events = sum(events), denom = sum(totals),
       pooled = as.numeric(pred$pred), lo = as.numeric(pred$ci.lb),
       hi = as.numeric(pred$ci.ub), tau2 = as.numeric(fit$tau2),
       I2 = as.numeric(fit$I2), fit = fit)
}

## Two-stage REML pooling of logit-transformed proportions.
## With kh = TRUE the interval uses modified Knapp-Hartung inference:
## the variance is scaled by q = max(1, q) and a t distribution on k-1 df
## is used (same convention as python/subgroup_analysis.py reml_pool()).
pool_proportions_reml <- function(events, totals, slab = NULL, kh = TRUE) {
  if (is.null(slab)) slab <- paste("Study", seq_along(events))
  dat <- escalc(measure = "PLO", xi = events, ni = totals, slab = slab)
  fit <- rma(yi, vi, data = dat, method = "REML")
  k <- fit$k
  tau2 <- as.numeric(fit$tau2)
  w <- 1 / (dat$vi + tau2)
  mu <- sum(w * dat$yi) / sum(w)
  var_wald <- 1 / sum(w)
  if (kh && k > 1) {
    q <- max(1, sum(w * (dat$yi - mu)^2) / (k - 1))
    se <- sqrt(q * var_wald)
    crit <- qt(0.975, df = k - 1)
    p <- 2 * pt(-abs(mu / se), df = k - 1)
  } else {
    q <- NA_real_
    se <- sqrt(var_wald)
    crit <- qnorm(0.975)
    p <- 2 * pnorm(-abs(mu / se))
  }
  ilogit <- function(x) exp(x) / (1 + exp(x))
  list(k = k, events = sum(events), denom = sum(totals),
       pooled = ilogit(mu), lo = ilogit(mu - crit * se),
       hi = ilogit(mu + crit * se), tau2 = tau2,
       I2 = as.numeric(fit$I2), q_kh = q, p = p, fit = fit)
}

## ---------------------------------------------------------------------------
## Demonstration on SYNTHETIC data (invented studies, invented counts).
## Run with: Rscript meta_analysis_proportions.R
## ---------------------------------------------------------------------------
demo_proportions <- function() {
  events <- c(3, 0, 5, 2, 7, 1, 4, 0, 6, 2, 3, 1)
  totals <- c(120, 45, 210, 88, 320, 60, 150, 30, 240, 95, 110, 52)
  slab <- paste("Example", LETTERS[1:12], 2013:2024)
  g <- pool_proportions_glmm(events, totals, slab)
  cat(sprintf("GLMM pool (synthetic): k = %d, %d/%d events, pooled = %.2f%% [%.2f, %.2f], tau^2 = %.3f, I^2 = %.1f%%\n",
              g$k, g$events, g$denom, 100 * g$pooled, 100 * g$lo, 100 * g$hi,
              g$tau2, g$I2))
  r <- pool_proportions_reml(events, totals, slab)
  cat(sprintf("REML pool (synthetic): k = %d, pooled = %.2f%% [%.2f, %.2f], tau^2 = %.3f, I^2 = %.1f%%\n",
              r$k, 100 * r$pooled, 100 * r$lo, 100 * r$hi, r$tau2, r$I2))
  invisible(list(glmm = g, reml = r))
}

if (sys.nframe() == 0L) demo_proportions()
