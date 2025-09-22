import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, classification_report, accuracy_score, confusion_matrix

# Step 1: Load Data
df = pd.read_csv('top_insta_influencers_data.csv')
print("Dataset loaded with shape:", df.shape)
print(df.head())

# Step 2: Data Preprocessing
replace_dict = {'b': 'e9', 'm': 'e6', 'k': 'e3', '%': ''}
cols_to_convert = ['posts', 'followers', 'avg_likes', '60_day_eng_rate', 'new_post_avg_like', 'total_likes']

for col in cols_to_convert:
    df[col] = df[col].replace(replace_dict, regex=True).astype(float)

# Fill missing countries with mode
df['country'].fillna(df['country'].mode()[0], inplace=True)

# Check missing values
print("Missing values per column:\n", df.isnull().sum())

# Step 3 (Optional): Visualizations
plt.figure(figsize=(10,6))
sns.histplot(df['followers'], bins=30, kde=True)
plt.title('Distribution of Followers')
plt.xlabel('Followers')
plt.show()

plt.figure(figsize=(10,6))
sns.scatterplot(x='followers', y='60_day_eng_rate', data=df, hue='country', alpha=0.7)
plt.title('Followers vs 60-Day Engagement Rate')
plt.xlabel('Followers')
plt.ylabel('60-Day Engagement Rate')
plt.show()

plt.figure(figsize=(10,6))
sns.histplot(df['influence_score'], bins=30, kde=True, color='skyblue')
plt.title('Distribution of Influence Score')
plt.xlabel('Influence Score')
plt.show()

# Step 4: Feature Engineering
df['like_follower_ratio'] = df['total_likes'] / df['followers']
df['post_follower_ratio'] = df['posts'] / df['followers']
df['avg_likes_ratio'] = df['avg_likes'] / df['followers']

# Step 5: Regression Model to Predict Influence Score
X = df[['followers', 'avg_likes', '60_day_eng_rate', 'new_post_avg_like', 'like_follower_ratio', 'post_follower_ratio']]
y = df['influence_score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

regressor = RandomForestRegressor(n_estimators=100, random_state=42)
regressor.fit(X_train_scaled, y_train)

y_pred = regressor.predict(X_test_scaled)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Random Forest Regression MSE: {mse:.3f}")
print(f"Random Forest Regression R2 Score: {r2:.3f}")

importances = pd.Series(regressor.feature_importances_, index=X.columns)
importances.sort_values().plot(kind='barh', title='Feature Importance')
plt.show()

plt.figure(figsize=(10,6))
plt.scatter(y_test, y_pred, alpha=0.7)
plt.plot([y.min(), y.max()], [y.min(), y.max()], '--', color='red')
plt.title("True vs Predicted Influence Score")
plt.xlabel("True Influence Score")
plt.ylabel("Predicted Influence Score")
plt.show()

# Step 6: Classification of Engagement Rate
bins = [0, 1, 3, df['60_day_eng_rate'].max()]
labels = ['Low', 'Medium', 'High']
df['engagement_rate_class'] = pd.cut(df['60_day_eng_rate'], bins=bins, labels=labels)

encoder = LabelEncoder()
df['country_encoded'] = encoder.fit_transform(df['country'])

X_cls = df[['followers', 'influence_score', 'country_encoded']]
y_cls = df['engagement_rate_class']

X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(X_cls, y_cls, test_size=0.2, random_state=42)

classifier = RandomForestClassifier(n_estimators=100, random_state=42)
classifier.fit(X_train_cls, y_train_cls)

y_pred_cls = classifier.predict(X_test_cls)

accuracy = accuracy_score(y_test_cls, y_pred_cls)
print(f'Classification Accuracy: {accuracy:.2f}')
print("Classification Report:\n", classification_report(y_test_cls, y_pred_cls))

cm = confusion_matrix(y_test_cls, y_pred_cls, labels=labels)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.xlabel('Predicted Class')
plt.ylabel('Actual Class')
plt.title('Confusion Matrix of Engagement Rate Classification')
plt.show()

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
sns.countplot(x=y_test_cls, order=labels, palette="viridis")
plt.title("Actual Class Distribution")
plt.xlabel("Engagement Rate Class")
plt.ylabel("Count")

plt.subplot(1, 2, 2)
sns.countplot(x=y_pred_cls, order=labels, palette="viridis")
plt.title("Predicted Class Distribution")
plt.xlabel("Engagement Rate Class")
plt.ylabel("Count")
plt.tight_layout()
plt.show()
