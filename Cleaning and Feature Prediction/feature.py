# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

# Step 1: Load Data
df = pd.read_csv('instagram_influencers_cleaned.csv')

# Step 2: Data Cleaning & Preprocessing
# Convert followers and engagement related columns from string with suffixes to numeric
replace_map = {'b': 'e9', 'm': 'e6', 'k': 'e3', '%': ''}
convert_columns = ['total_likes', 'posts', 'followers', 'avg_likes', '60_day_eng_rate', 'new_post_avg_like']

for col in convert_columns:
    df[col] = df[col].astype(str).replace(replace_map, regex=True).astype(float)

# Fill missing country data with mode
df['country'].fillna(df['country'].mode()[0], inplace=True)

# Step 3: Feature Engineering
# Encode country as numeric feature
encoder = LabelEncoder()
df['country_encoded'] = encoder.fit_transform(df['country'])

# Step 4: Select features and target variable
features = ['followers', 'influence_score', 'avg_likes', 'new_post_avg_like', 'country_encoded']
target = '60_day_eng_rate'

X = df[features]
y = df[target]

# Step 5: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 6: Model Training - Random Forest Regressor
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Step 7: Predictions
y_pred = model.predict(X_test)

# Step 8: Evaluation Metrics
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse:.4f}")
print(f"Root Mean Squared Error: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")

# Step 9: Save Predictions for Power BI
results_df = X_test.copy()
results_df['Actual_60_day_eng_rate'] = y_test.values
results_df['Predicted_60_day_eng_rate'] = y_pred
results_df['Prediction_Residual'] = results_df['Actual_60_day_eng_rate'] - results_df['Predicted_60_day_eng_rate']

results_df.to_csv('instagram_engagement_predictions.csv', index=False)
print("Predictions saved to 'instagram_engagement_predictions.csv'")

# Step 10: Feature Importance Chart
feature_importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=True)
plt.figure(figsize=(8, 6))
feature_importances.plot(kind='barh', color='teal')
plt.title('Feature Importance for Engagement Rate Prediction')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.close()

# Step 11: Actual vs Predicted Engagement Scatter Plot
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.7)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel('Actual Engagement Rate')
plt.ylabel('Predicted Engagement Rate')
plt.title('Actual vs Predicted Engagement Rate')
plt.tight_layout()
plt.savefig('actual_vs_predicted_scatter.png')
plt.close()

# Step 12: Residuals Distribution Histogram
plt.figure(figsize=(8, 6))
sns.histplot(results_df['Prediction_Residual'], bins=30, kde=True, color='coral')
plt.title('Distribution of Prediction Residuals')
plt.xlabel('Residual (Actual - Predicted)')
plt.tight_layout()
plt.savefig('residuals_histogram.png')
plt.close()

# Step 13: Followers vs Engagement Rate Scatter Plot by Country
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='followers', y='60_day_eng_rate', hue='country', alpha=0.6, palette='tab10')
plt.title('Followers vs 60-Day Engagement Rate by Country')
plt.xlabel('Followers')
plt.ylabel('60-Day Engagement Rate')
plt.legend(bbox_to_anchor=(1, 1))
plt.tight_layout()
plt.savefig('followers_vs_engagement.png')
plt.close()

# Step 14: Country-wise Average Engagement Rate Bar Chart
country_avg_engage = df.groupby('country')['60_day_eng_rate'].mean().sort_values(ascending=False)
plt.figure(figsize=(10, 6))
sns.barplot(x=country_avg_engage.values, y=country_avg_engage.index, palette='viridis')
plt.title('Average 60-Day Engagement Rate by Country')
plt.xlabel('Average Engagement Rate (%)')
plt.ylabel('Country')
plt.tight_layout()
plt.savefig('country_average_engagement.png')
plt.close()
