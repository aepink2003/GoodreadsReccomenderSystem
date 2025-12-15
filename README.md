Goodreads Recommendation System- Project for CSE 258R (Reccomender Systems) @ UCSD

This project implements an end-to-end recommendation pipeline using Goodreads interaction and review data. The system addresses three related tasks: rating prediction, read prediction, and category (genre) prediction, with an emphasis on model evaluation and comparison against baselines.

Overview

Rating Prediction
	•	Implemented matrix factorization with user/item biases trained via stochastic gradient descent.
	•	Compared baseline predictors (user and item means) against an enhanced stacked model.
	•	Used a holdout validation set and retained model improvements based on reduced mean squared error.

Read Prediction
	•	Framed as a binary classification task using user reading history.
	•	Engineered features including popularity, user activity, and similarity metrics.
	•	Trained a gradient boosting classifier and selected decision thresholds using validation performance.

Category Prediction
	•	Applied TF-IDF (unigrams and bigrams) on review text with additional metadata features.
	•	Trained a multinomial logistic regression model for genre classification.

Tools & Techniques
	•	Python, NumPy, pandas
	•	scikit-learn
	•	Matrix factorization
	•	Gradient boosting
	•	Logistic regression
	•	TF-IDF and feature engineering
	•	Train/validation splits and model comparison

Outputs

The pipeline generates prediction files for:
	•	Rating prediction
	•	Read prediction
	•	Category prediction

