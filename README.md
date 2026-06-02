# -Linear-Multiple-Linear-Regression
Steps Performed<br>
<ul>
<li>Data Ingestion & Cleaning: Loaded the structural housing profile into Pandas and executed listwise deletion (df.dropna) to eliminate missing records, securing data integrity before modeling.
<li>Categorical-to-Numerical Preprocessing: Standardized text attributes by mapping binary features (mainroad, airconditioning, etc.) to logical 1/0 inputs, preparing qualitative variables for matrix multiplication.
<li>Dimensional Encoding: Implemented One-Hot Encoding on the multi-class furnishingstatus attribute while dropping the baseline variable (drop_first=True) to seamlessly bypass the dummy variable trap (multicollinearity).
<li>Dataset Partitioning: Segmented the preprocessed feature matrices and target array (price) into isolated 80% training and 20% testing subsets with a locked seed (random_state=42) to guarantee repeatable evaluation baselines.
<li>Simple Linear Modeling: Trained a baseline LinearRegression model using area alone, capturing its separate linear trajectory, and evaluating its independent fit using MAE, MSE, and $R^2$ scores.
<li>Multivariate Dimensional Expansion: Constructed an advanced Multiple Linear Regression system incorporating spatial, structural (bedrooms, bathrooms), and environmental variables simultaneously to calculate comprehensive, multi-variable price adjustments.
<li>Trend Visualization: Rendered an explicit scatter and line-of-best-fit visualization for the single-predictor model using Matplotlib to analyze visually how property sizing patterns track against actual price spreads.
</ul>
