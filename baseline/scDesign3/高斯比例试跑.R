suppressPackageStartupMessages(library(scDesign3))
suppressPackageStartupMessages(library(SingleCellExperiment))
args <- commandArgs(trailingOnly=TRUE)
out <- args[[1]]
p <- as.integer(args[[2]])
family <- if (length(args) >= 3 && args[[3]] == "binomial") "binomial" else "gaussian"
set.seed(42)
labels <- read.csv(file.path(out, "labels.csv"), check.names=FALSE)$Subclass
x <- as.matrix(read.delim(gzfile(file.path(out, sprintf("train_%d.tsv.gz", p))), check.names=FALSE))
x <- t(x)
colnames(x) <- sprintf("cell_%d", seq_len(ncol(x)))
sce <- SingleCellExperiment(assays=list(proportions=x), colData=DataFrame(Subclass=factor(labels), row.names=colnames(x)))
t0 <- proc.time()[[3]]
fit <- scdesign3(sce=sce, assay_use="proportions", celltype="Subclass", other_covariates=NULL,
                mu_formula="Subclass", sigma_formula="1", family_use=family, ncell=2600,
                n_cores=1, corr_formula="1", copula="gaussian", DT=FALSE, nonnegative=FALSE,
                nonzerovar=FALSE, return_model=FALSE, trace=TRUE)
writeLines(sprintf('scDesign3 version %s\nFit and draw seconds %.3f\n', packageVersion("scDesign3"), proc.time()[[3]]-t0),
           file.path(out, sprintf("run_%d.txt", p)))
print(names(fit))
print(lapply(fit, dim))
saveRDS(fit, file.path(out, sprintf("result_%d.rds", p)), compress=FALSE)
if (!is.null(fit$new_count) && !is.null(fit$new_covariate)) {
    simulated <- if (is.list(fit$new_count)) fit$new_count[[1]] else fit$new_count
    write.table(t(simulated), gzfile(file.path(out, sprintf("simulated_%d.tsv.gz", p))), sep="\t",
                row.names=FALSE, col.names=TRUE, quote=FALSE)
    write.csv(fit$new_covariate, file.path(out, sprintf("covariates_%d.csv", p)), row.names=FALSE)
}
