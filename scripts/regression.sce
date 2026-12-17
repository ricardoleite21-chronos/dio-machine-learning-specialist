// OLS independently in Scilab, with the same Python-exported split.
// Run from repository root: scilab-cli -nb -f scripts/regression.sce
folder = getenv("ML_OUTPUT_DIR", "outputs");
train = csvRead(folder + "/regression_train.csv", ",", ".", "double", [], [], [], 1);
test = csvRead(folder + "/regression_test.csv", ",", ".", "double", [], [], [], 1);
X = [ones(size(train,1),1), train(:,1:$-1)];
Xt = [ones(size(test,1),1), test(:,1:$-1)];
beta = X \ train(:,$);
pred = Xt * beta;
rmse = sqrt(mean((test(:,$)-pred).^2));
mprintf("Scilab OLS RMSE: %.10f\n", rmse);
csvWrite([size(test,1), rmse], folder + "/scilab_regression.csv");
exit;
