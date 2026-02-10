import pandas as pd

data = {
    "experience_years" : [1,2,3,4,5],
    "salary_lpa" : [3,4,5,6,7]
}

df = pd.DataFrame(data)
df.loc[2, 'salary_lpa'] = None
df = df.dropna()
X = df[['experience_years']]
y = df['salary_lpa']

from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X,y)

# Save the model for deployment
import joblib
joblib.dump(model, 'salary_model.pkl')
print("Model saved as salary_model.pkl")
