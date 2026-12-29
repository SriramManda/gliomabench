# Optional R reference wrapper for mixOmics::DIABLO multi-omics integration.
# Usage: Rscript scripts/diablo_runner.R <fold_dir> <out_csv>
# Requires: install.packages("BiocManager"); BiocManager::install("mixOmics")

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript scripts/diablo_runner.R <fold_dir> <out_csv>")
}

fold_dir <- args[1]
out_csv <- args[2]

if (!requireNamespace("mixOmics", quietly = TRUE)) {
  stop("Package 'mixOmics' is required. Install via BiocManager::install('mixOmics').")
}

library(mixOmics)

rna <- as.matrix(read.csv(file.path(fold_dir, "rna_train.csv"), row.names = 1))
meth <- as.matrix(read.csv(file.path(fold_dir, "methylation_train.csv"), row.names = 1))
cnv <- as.matrix(read.csv(file.path(fold_dir, "cnv_train.csv"), row.names = 1))
mut <- as.matrix(read.csv(file.path(fold_dir, "mutation_train.csv"), row.names = 1))
y <- as.factor(read.csv(file.path(fold_dir, "y_train.csv"))[[1]])

X_train <- list(rna = rna, methylation = meth, cnv = cnv, mutation = mut)
design <- matrix(0.15, ncol = length(X_train), nrow = length(X_train),
                 dimnames = list(names(X_train), names(X_train)))
diag(design) <- 0

model <- block.splsda(
  X = X_train,
  Y = y,
  ncomp = 2,
  keepX = list(rna = c(20, 20), methylation = c(20, 20), cnv = c(15, 15), mutation = c(15, 15)),
  design = design
)

X_test <- list(
  rna = as.matrix(read.csv(file.path(fold_dir, "rna_test.csv"), row.names = 1)),
  methylation = as.matrix(read.csv(file.path(fold_dir, "methylation_test.csv"), row.names = 1)),
  cnv = as.matrix(read.csv(file.path(fold_dir, "cnv_test.csv"), row.names = 1)),
  mutation = as.matrix(read.csv(file.path(fold_dir, "mutation_test.csv"), row.names = 1))
)

pred <- predict(model, newdata = X_test, dist = "centroids.dist")
probs <- pred$AveragedPredict.class
write.csv(data.frame(pred = probs[, 1]), out_csv, row.names = FALSE)
message("Saved DIABLO predictions to ", out_csv)
