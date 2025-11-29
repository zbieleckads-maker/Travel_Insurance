# 🧠 Machine Learning Classification Pipeline

This project showcases a machine learning workflow, focused on building and evaluating classification models using a combination of preprocessing techniques and ensemble strategies. The code is designed for reproducibility and extensibility, supporting experimentation with multiple classifiers, feature transformations, and hyperparameter tuning approaches.

## 🎯 Project Goals

- Analyze the dataset to detect and handle missing values, duplicated entries, and outliers.
- Use data visualization techniques to identify the most influential features contributing to travel insurance purchases.
- Perform statistical inference to generalize findings from the sample to the broader population of India in 2019.
- Conduct statistical tests to evaluate differences in travel insurance purchasing behavior across demographic or behavioral groups segmented by selected features.
- Apply multiple machine learning algorithms to predict customer behavior and identify the most effective model based on performance metrics.
- Evaluate models using **F1 score** to handle class imbalance.
- Leverage ensemble methods like **Stacking** and **Voting** for improved accuracy.

## 🛠️ Libraries Used

| Category               | Libraries & Tools |
|------------------------|-------------------|
| Data Handling          | `pandas`, `numpy` |
| Visualization          | `seaborn`, `matplotlib` |
| Statistical Testing    | `scipy.stats`, `chi2_contingency` |
| Modeling               | `sklearn` modules: Logistic Regression, KNN, Decision Tree, Random Forest, Dummy Classifier |
| Preprocessing          | `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `KBinsDiscretizer` |
| Model Optimization     | `GridSearchCV`, `RandomizedSearchCV` |
| Evaluation             | `f1_score` |
| Ensembling             | `StackingClassifier`, `VotingClassifier` |

## 📈 Outcomes

- The dataset appears to be travel-biased; the individuals represented reflect a segment of the population that engages in travel, and therefore do not represent the general population of India in 2019.
- Among the models tested—logistic regression, K-Nearest Neighbors, decision trees, and random forest—the random forest algorithm demonstrated the best performance on both training and test datasets.
- Removing less important features slightly decreased the model’s F1 score but improved its interpretability, especially for tree-based models.
- Binning variables like age and family size improved performance in linear models, particularly logistic regression.

## Contact:
zmetsulevich@gmail.com
