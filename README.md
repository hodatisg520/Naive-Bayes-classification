# Travel Insurance Prediction using Naive Bayes

## 📌 Project Overview
This project aims to predict whether a customer will purchase travel insurance based on their demographic and employment information. By leveraging machine learning models, specifically **Gaussian Naive Bayes** and **Mixed Naive Bayes**, this project demonstrates a complete end-to-end data science workflow from data preprocessing to model evaluation and hyperparameter tuning.

## 🚀 Key Machine Learning Skills Demonstrated
*   **Predictive Modeling:** Implemented and compared multiple classification algorithms (GaussianNB, MixedNB) to solve a real-world predictive modeling problem.
*   **Hyperparameter Tuning:** Utilized `GridSearchCV` combined with Cross-Validation to systematically find the optimal `var_smoothing` hyperparameter for the Gaussian Naive Bayes model. This approach prevents overfitting and improves the model's ability to generalize to unseen data.
*   **Data Preprocessing & Feature Engineering:** Handled categorical and numerical data appropriately, encoding variables to suit the specific assumptions of different Naive Bayes algorithms. Split data into training and testing sets (80/20) to ensure rigorous and unbiased model evaluation.
*   **Exploratory Data Analysis (EDA):** Performed comprehensive data analysis and visualization using `pandas`, `matplotlib`, and `seaborn` to uncover insights, understand feature distributions, and identify strong predictors for the target variable.
*   **Robust Model Evaluation:** Evaluated model performance using robust metrics including **Precision, Recall, and F1-Score**, choosing appropriate metrics for an imbalanced classification problem rather than relying solely on accuracy.

## 📊 Dataset
The dataset `travel-insurance.csv` contains customer attributes such as:
*   `Age`: Age of the customer
*   `Employment Type`: The sector in which the customer is employed
*   `GraduateOrNot`: Whether the customer is a college graduate
*   `AnnualIncome`: The yearly income of the customer
*   `FamilyMembers`: Number of members in the customer's family
*   `ChronicDisease`: Whether the customer suffers from any major diseases
*   `FrequentFlyer`: Customer's history of booking air tickets frequently
*   `EverTravelledAbroad`: Has the customer ever travelled to a foreign country
*   **Target Variable (`TravelInsurance`):** Binary classification (1 if the customer bought the insurance, 0 otherwise).

## 🛠️ Methodology
1.  **Data Cleaning & EDA:** Loaded data, checked for missing values, and visualized statistical distributions to understand data patterns.
2.  **Data Preparation:** Separated features and the target variable, performed necessary categorical encoding, and partitioned the dataset.
3.  **Model Training & Optimization (GaussianNB):** Trained a Gaussian Naive Bayes model. Applied `GridSearchCV` to iteratively test and find the best `var_smoothing` parameter.
4.  **Model Training (MixedNB):** Trained a Mixed Naive Bayes model, which is designed to handle a mix of categorical and continuous data naturally without violating the independence assumption.
5.  **Evaluation & Comparison:** Compared both models side-by-side using Precision, Recall, and F1-Score to determine the most effective approach for predicting insurance purchases.

## 💻 Technologies & Libraries Used
*   **Python**
*   **Scikit-Learn:** Machine learning algorithms, GridSearchCV, and evaluation metrics.
*   **Mixed Naive Bayes (`mixed-naive-bayes`):** Handling mixed data types.
*   **Pandas & NumPy:** Data manipulation and numerical operations.
*   **Matplotlib & Seaborn:** Data visualization.

## 💡 Conclusion
By rigorously testing and tuning these models, this project highlights the importance of choosing the right algorithm for mixed data types and the critical role of hyperparameter tuning in maximizing model performance.
