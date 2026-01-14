# Goodreads Recommendation System  
### End-to-End Recommender Systems Project (UCSD CSE 258R)

## TL;DR
Built an end-to-end recommendation pipeline using Goodreads interaction and review data.  
Addressed three recommendation tasks — rating prediction, read prediction, and category (genre) prediction — and evaluated multiple models against strong baselines using validation-driven selection.

---

## Overview
This project implements a comprehensive recommendation system using Goodreads user–item interactions and review text. The goal is to explore and compare different modeling approaches across multiple recommendation tasks, emphasizing evaluation methodology and principled model selection.

The pipeline covers:
- Rating prediction using collaborative filtering
- Read prediction as a binary recommendation task
- Category (genre) prediction using textual and metadata features
- Baseline comparisons and validation-based model selection

---

## Problem Statement
Recommender systems must balance personalization, scalability, and predictive accuracy across different user-facing tasks. A single dataset can support multiple recommendation objectives, each requiring different modeling assumptions and evaluation strategies.

### Objective
Design, implement, and evaluate models for three core recommendation tasks using shared interaction data, selecting models based on validation performance relative to meaningful baselines.

---

## Tasks & Approach

### Rating Prediction
- Implemented matrix factorization with user and item bias terms
- Trained models using stochastic gradient descent
- Compared against baseline predictors (global mean, user mean, item mean)
- Used a holdout validation set and retained improvements based on reduced mean squared error (MSE)

### Read Prediction
- Framed as a binary classification task predicting whether a user would read a book
- Engineered features including:
  - Item popularity
  - User activity levels
  - Similarity-based interaction features
- Trained a gradient boosting classifier
- Selected decision thresholds based on validation performance

### Category (Genre) Prediction
- Applied TF-IDF feature extraction using unigrams and bigrams on review text
- Incorporated additional metadata features
- Trained a multinomial logistic regression model for genre classification

---

## Evaluation Strategy
- Train/validation splits used consistently across tasks
- Model selection driven by validation metrics rather than training performance
- Explicit baseline comparisons to quantify model improvements

---

## Outputs
The pipeline generates prediction files for:
- Rating prediction
- Read prediction
- Category (genre) prediction

Each task produces outputs suitable for downstream evaluation or deployment.

---

## Tools & Techniques
- **Language:** Python  
- **Data Processing:** NumPy, pandas  
- **Modeling:** scikit-learn  
- **Techniques:**  
  - Matrix factorization  
  - Gradient boosting  
  - Logistic regression  
  - TF-IDF and feature engineering  
- **Evaluation:** Train/validation splits, baseline comparison  

---

## Key Takeaways
- Collaborative filtering benefits significantly from bias terms and proper regularization
- Feature engineering and threshold selection are critical for binary recommendation tasks
- Text-based features provide strong signal for category prediction when combined with metadata
- Rigorous validation is essential for fair comparison across recommendation approaches
