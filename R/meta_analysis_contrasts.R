#!/usr/bin/env Rscript
## ============================================================================
## Meta-analysis of two-arm contrasts (R version)
##
## Purpose
##   Pool two-arm contrasts (risk ratios, risk differences, mean differences,
##   odds ratios) with a random-effects REML model fitted by metafor, and
##   report intervals with MODIFIED Knapp-Hartung inference: the pooled
##   variance is scaled by q* = max(1, q), where q is the weighted residual
##   mean square, and a t distribution on k-1 degrees of freedom is used
##   (Rover, Knapp and Friede 2015). This guards against the anti-conservative
##   Wald intervals that REML alone gives when k is small.
##
##   The same estimator is implemented in Python as reml_pool(kh = TRUE) in
##   python/subgroup_analysis.py; the R and Python versions were written to
##   the same formulas and cross-checked against each other on the same
##   inputs during development of the toolkit.
##
##   Helpers:
##     mkh(fit)       modified Knapp-Hartung summary of a fitted rma object
##     one(yi, vi)    single-study effect with a Wald interval
##     show_pool()    print a pooled result (ratio or additive scale)
##     show_one()     print a single-study result
##     rr_dat(), rd_dat(), md_dat(), or_dat(): metafor::escalc wrappers that
##                    keep group 1 as the first (index) group throughout
##
## Inputs
##   Standard metafor escalc inputs: for binary outcomes ai/n1i (events and
##   total in group 1) and ci/n2i (events and total in group 2); for
##   continuous outcomes m1i/sd1i/n1i and m2i/sd2i/n2i.
##
## Outputs
##   Printed pooled estimates with 95% CI, p-value, tau^2, I^2, Cochran's Q,
##   the modified Knapp-Hartung scaling factor, and a prediction interval
##   when k >= 4 (computed with the modified Knapp-Hartung SE).
##
## Requirements: R with the metafor package.
## ============================================================================

suppressPackageStartupMessages(library(metafor))

## Modified Knapp-Hartung summary of a fitted REML rma object.
## Returns the pooled estimate (analysis scale), mKH SE/CI/p, tau^2, I^2, Q,
## and (k >= 4) the prediction interval computed with the mKH SE.
mkh <- function(fit) {
  k    <- fit$k
  yi   <- as.numeric(fit$yi)
  vi   <- as.numeric(fit$vi)
  tau2 <- as.numeric(fit$tau2)
  w    <- 1 / (vi + tau2)
  mu   <- sum(w * yi) / sum(w)
  stopifnot(abs(mu - as.numeric(fit$beta)) < 1e-6)
  q    <- sum(w * (yi - mu)^2) / (k - 1)
  varW <- 1 / sum(w)
  varM <- max(1, q) * varW
  seM  <- sqrt(varM)
  tc   <- qt(0.975, df = k - 1)
  res  <- list(k = k, mu = mu, se = seM, ci = mu + c(-1, 1) * tc * seM,
               p = 2 * pt(-abs(mu / seM), df = k - 1), q = q,
               tau2 = tau2, I2 = as.numeric(fit$I2), Q = as.numeric(fit$QE),
               Qp = as.numeric(fit$QEp))
  if (k >= 4) {
    half <- qt(0.975, df = k - 2) * sqrt(tau2 + varM)
    res$pi <- mu + c(-1, 1) * half
  }
  res
}

## Single-study effect (log scale for ratio measures; raw for RD/MD).
one <- function(yi, vi) {
  se <- sqrt(vi)
  list(mu = yi, se = se, ci = yi + c(-1, 1) * 1.96 * se,
       p = 2 * pnorm(-abs(yi / se)))
}

fmt <- function(x, d = 3) formatC(x, format = "f", digits = d)

show_pool <- function(label, s, transf = exp) {
  cat("---", label, "---\n")
  cat("k =", s$k, " pooled =", fmt(transf(s$mu)), " 95% CI", fmt(transf(s$ci[1])), "to",
      fmt(transf(s$ci[2])), " p =", format.pval(s$p, digits = 3, eps = 0.001), "\n")
  cat("tau^2 =", fmt(s$tau2, 4), " I^2 =", fmt(s$I2, 1), "%  Q =", fmt(s$Q, 2),
      " Qp =", format.pval(s$Qp, digits = 3, eps = 0.001),
      "  q(mKH) =", fmt(s$q, 3), "\n")
  if (!is.null(s$pi)) cat("95% PI:", fmt(transf(s$pi[1])), "to", fmt(transf(s$pi[2])), "\n")
  cat("\n")
  invisible(s)
}

show_one <- function(label, s, transf = exp) {
  cat("---", label, "(single study) ---\n")
  cat("effect =", fmt(transf(s$mu)), " 95% CI", fmt(transf(s$ci[1])), "to",
      fmt(transf(s$ci[2])), " p =", format.pval(s$p, digits = 3, eps = 0.001), "\n\n")
  invisible(s)
}

## escalc wrappers; group 1 is always the index group.
rr_dat <- function(ai, n1i, ci, n2i, slab)
  escalc(measure = "RR", ai = ai, n1i = n1i, ci = ci, n2i = n2i, slab = slab)
rd_dat <- function(ai, n1i, ci, n2i, slab, ...)
  escalc(measure = "RD", ai = ai, n1i = n1i, ci = ci, n2i = n2i, slab = slab, ...)
or_dat <- function(ai, n1i, ci, n2i, slab)
  escalc(measure = "OR", ai = ai, n1i = n1i, ci = ci, n2i = n2i, slab = slab)
md_dat <- function(m1i, sd1i, n1i, m2i, sd2i, n2i, slab)
  escalc(measure = "MD", m1i = m1i, sd1i = sd1i, n1i = n1i,
         m2i = m2i, sd2i = sd2i, n2i = n2i, slab = slab)

## Pool a contrast dataset with REML and print the modified Knapp-Hartung
## summary. transf = exp for ratio measures, identity for RD/MD.
pool_contrast <- function(dat, label, transf = exp) {
  fit <- rma(yi, vi, data = dat, method = "REML")
  show_pool(label, mkh(fit), transf = transf)
}

## ---------------------------------------------------------------------------
## Demonstration on SYNTHETIC data (invented studies, invented counts).
## Run with: Rscript meta_analysis_contrasts.R
## ---------------------------------------------------------------------------
demo_contrasts <- function() {
  dat <- rr_dat(ai = c(14, 9, 21, 6, 17), n1i = c(80, 64, 120, 50, 95),
                ci = c(8, 11, 12, 7, 10),  n2i = c(78, 60, 118, 52, 90),
                slab = paste("Example", LETTERS[1:5], 2019:2023))
  pool_contrast(dat, "Synthetic risk ratio pool (group 1 vs group 2)")
}

if (sys.nframe() == 0L) demo_contrasts()
