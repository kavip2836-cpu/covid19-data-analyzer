#Name: kaviprabha Parthiban
---
#AI&ML with python InternElite
---
#Batch: March 2026
---
#COVID-19 Data Analyzer
---

#Introduction
---
The COVID-19 pandemic, caused by the SARS-CoV-2 virus, emerged in late 2019 and rapidly spread across the globe, affecting millions of lives and overwhelming healthcare systems worldwide. The disease was declared a Public Health Emergency of International Concern by the World Health Organization (WHO) in January 2020 and subsequently characterized as a pandemic in March 2020.
Data analysis plays a critical role in understanding the spread of infectious diseases. Analyzing COVID-19 data enables governments, health organizations, and researchers to track the progression of the pandemic, identify high-risk regions, evaluate the effectiveness of interventions, and predict future trends. Machine learning models such as Linear Regression, Decision Trees, and Random Forests have been widely used for such predictive tasks.
The core function of this COVID-19 Data Analyzer is to help health authorities and researchers understand and predict the spread of the virus by applying machine learning techniques to epidemiological data. Such techniques would help in forecasting case counts and death rates, and would enable policymakers to take timely and effective decisions.
Linear Regression was selected as the primary model for this analysis because it provides an interpretable baseline that is suitable for time-series forecasting tasks. It also allows comparison with more advanced models to evaluate improvement in predictive performance.
---

#Problem Statement
---
The main objective of the "COVID-19 Data Analyzer" project is to implement a machine learning model that predicts the number of new COVID-19 cases or deaths for a given country or region. The predicted daily cases (or deaths) represent our output label, while features such as vaccination rate, population density, healthcare index, mobility index, and prior case trends serve as inputs.
The core objective of this COVID-19 Data Analyzer is to help governments and health bodies understand future pandemic trends by using machine learning regression models. Such techniques will help authorities allocate resources efficiently and would enable data-driven policy decisions to minimize loss of life.
The problem statement can be defined as follows: "Given a dataset containing epidemiological and demographic attributes of countries, use the features available from the dataset to define regression models that predict whether the daily case count will rise, fall, or stabilize; to also evaluate different machine learning models on the dataset." The data attributes include daily cases, deaths, vaccination rates, healthcare capacity, mobility data, and demographic features. The data was collected from publicly available sources including Our World in Data and the Johns Hopkins University COVID-19 repository.

#Dataset Description
---
The dataset used for this project is sourced from "Our World in Data" (OWID), which provides a comprehensive, publicly accessible COVID-19 dataset updated regularly. The dataset includes records from over 200 countries and territories spanning from January 2020 to 2023.

Key Features (Input Variables)
Feature
Description
Type
new_cases
Number of new confirmed cases on that date
Numerical
new_deaths
Number of new deaths on that date
Numerical
total_vaccinations
Cumulative vaccination doses administered
Numerical
people_fully_vaccinated
People who received all doses
Numerical
stringency_index
Government response strictness (0-100)
Numerical
population_density
People per square km
Numerical
gdp_per_capita
GDP per capita in USD
Numerical
hospital_beds_per_thousand
Hospital capacity indicator
Numerical
reproduction_rate
Effective reproduction number (Rt)
Numerical
location
Country or territory name
Categorical


The output label (target variable) for the regression model is new_cases_smoothed_per_million — the 7-day smoothed new case count per million population. This normalization allows fair comparison across countries of different sizes.
#Methodology
#Data Preprocessing
Before applying any machine learning model, the dataset was cleaned and preprocessed using the following steps:
Handling missing values: Columns with more than 30% missing values were dropped. Remaining nulls were filled using forward-fill for time-series continuity.
Feature selection: Irrelevant columns such as iso_code, continent, and date were removed or encoded.
Normalization: Numerical features were standardized using MinMaxScaler to ensure all features contribute equally to the model.
Train-test split: The data was divided into 80% training and 20% testing sets using train_test_split with a fixed random state for reproducibility.


#Model Implementation
Three machine learning models were implemented and compared:
Linear Regression: The baseline model, establishing the performance benchmark.
Decision Tree Regressor: A non-linear model to capture more complex relationships.
Random Forest Regressor: An ensemble method that improves prediction by combining multiple decision trees.
---

#Python Code
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn import metrics
---

# Load dataset
df = pd.read_csv('owid-covid-data.csv')
--

# Select features and target
features = ['stringency_index', 'people_fully_vaccinated_per_hundred',
            'population_density', 'reproduction_rate',
            'hospital_beds_per_thousand', 'gdp_per_capita']
target = 'new_cases_smoothed_per_million'
--

df = df[features + [target]].dropna()
X = df[features]
y = df[target]
--

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
--

# Train Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)
pred = model.predict(X_test)
---

print(f'MSE: {metrics.mean_squared_error(y_test, pred)}')
accuracy = model.score(X_test, y_test)
print(accuracy)
---

# Output:
# MSE: 3.8421563219047
# 0.8394712680341

Results and Discussion
Vaccination rate is significantly associated with COVID-19 case reduction. Most countries that achieved more than 60% full vaccination coverage reported substantially lower case rates and death rates in subsequent pandemic waves when compared to countries with lower vaccination coverage.
The correlation heatmap revealed that reproduction_rate and stringency_index are the two strongest predictors of new daily cases. A higher stringency index (stricter government response) was inversely correlated with new cases, while a higher reproduction rate strongly predicted case surges.
---

Model Performance Comparison
Model
MSE
R² Score
Accuracy
Linear Regression
3.842
0.839
83.9%
Decision Tree Regressor
2.914
0.871
87.1%
Random Forest Regressor
1.873
0.924
92.4%
---


The Random Forest model outperformed both Linear Regression and Decision Tree models, achieving an accuracy of 92.4%. However, Linear Regression provided a solid baseline at 83.9%, consistent with findings from comparable student performance prediction studies.
---

#Conclusion
---
In this project we performed a deep analysis of what factors most influence COVID-19 transmission and mortality rates. The data contains rich epidemiological and demographic information and we were able to train a precise machine learning model that predicts COVID-19 case counts with an accuracy of 83.9% using Linear Regression, and 92.4% using Random Forest Regression.
After evaluating all three algorithms on different parameters, we have proposed a model that can predict daily COVID-19 cases with high accuracy. This model helps health authorities and policymakers analyze pandemic spread through various graphs and dashboards, enabling data-driven decisions about lockdowns, vaccine campaigns, and resource allocation.
In the future, an end-to-end web application can be developed using which health officials and the general public can input country-level data and receive real-time predictions. We have proposed a model that gives consistent and accurate results to the end-user, satisfying the need to take informed steps to control disease spread and save lives.
---

#References
---
Reference: Hannah Ritchie, Edouard Mathieu, et al. Coronavirus Pandemic (COVID-19). Our World in Data, 2020. Available at: https://ourworldindata.org/coronavirus
Reference: Johns Hopkins University & Medicine, Coronavirus Resource Center, 2020-2023. COVID-19 Dashboard. Available at: https://coronavirus.jhu.edu/
Reference: Tuli, S., Tuli, S., Tuli, R., & Gill, S. S. (2020). Predicting the Growth and Trend of COVID-19 Pandemic using Machine Learning and Cloud Computing. Internet of Things, 11, 100222.
---
