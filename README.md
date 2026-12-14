# Credit Card Default Prediction

Predicts whether a credit card customer will default next month, using the UCI
"Default of Credit Card Clients" dataset (30,000 customers in Taiwan, 2005).
Six models are compared to see how performance changes with model complexity.

## Dataset
- Source: UCI Machine Learning Repository, dataset id 350
- 23 features: credit limit, demographics, 6 months of repayment status,
  bill amounts and payment amounts
- Target: default payment next month. About 22% of customers default, so the
  data is imbalanced

## Approach
1. Cleaning: merged undocumented EDUCATION and MARRIAGE codes into "others";
   renamed columns to readable names
2. EDA: default rate by repayment status, education, marriage, age and credit
   limit; correlation heatmap; distributions of the money columns
3. Stratified 80/20 train/test split; features scaled for Logistic Regression only
4. Models: Logistic Regression, Decision Tree, Random Forest, AdaBoost,
   Gradient Boosting, XGBoost
5. Evaluation: ROC-AUC, PR-AUC, precision, recall and F1 on the test set, plus
   5-fold stratified cross-validation on the training data. Accuracy alone is
   misleading because predicting "no default" for everyone already scores
   about 78%
6. SHAP values to see which features drive XGBoost predictions

## Results

![Model comparison](images/model_comparison.png)

![SHAP summary](images/shap_summary.png)

## Limitations
- Data comes from one bank in 2005, so results may not transfer to other lenders
- Hyperparameters were set by hand and not searched extensively
- Models use the default 0.5 decision threshold, which favours the majority class

## Run it
Open `Loan_Default_Prediction.ipynb` in Google Colab, or locally:

    pip install -r requirements.txt
