# Independent validation of OLS using base R (same Python-exported split).
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 1) stop("Usage: Rscript scripts/regression.R OUTPUT_DIR")
folder <- args[1]
train <- read.csv(file.path(folder, "regression_train.csv"))
test <- read.csv(file.path(folder, "regression_test.csv"))
model <- lm(y ~ ., data=train)
pred <- predict(model, newdata=test)
rmse <- sqrt(mean((test$y - pred)^2))
write.csv(data.frame(engine="R base lm", rows=nrow(test), rmse=rmse),
          file.path(folder, "r_regression.csv"), row.names=FALSE)
cat("R OLS RMSE:", rmse, "\n")
