# Part A – Data Understanding & Exploration
The Spotify–YouTube dataset was selected because it contains real-world music streaming data with both numerical and categorical variables. It allows analysis of cross-platform engagement and is suitable for preprocessing, visualization, and feature selection techniques such as PCA and LDA.
# 1. Import Required Libraries

The dataset Spotify_Youtube.csv contains information about songs, artists, albums, YouTube views, and Spotify streams.
The dataset helps analyze the relationship between video engagement on YouTube and audio streaming performance on Spotify.

Important attributes include:

Artist – Name of the artist who performed the track

Track – Song title

Album – Album name

Views – Total YouTube views

Stream – Total Spotify streams

This dataset allows analysis of music popularity trends across streaming platforms
# Core libraries
import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Preprocessing
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# Feature Selection
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

# Ignore warnings
import warnings
warnings.filterwarnings("ignore")

# Style
sns.set(style='whitegrid')
# 2. Load Dataset
df = pd.read_csv("Spotify_Youtube.csv", encoding='latin1')
# 3. Data Exploration(View Dataset)
Objective of the Analysis

The main objectives of this analysis are:

• To understand the structure and characteristics of the dataset

• To clean and preprocess the data for accurate analysis

• To identify the most popular artists and tracks

• To analyze the relationship between YouTube views and Spotify streams

• To extract insights about music popularity across digital platforms
df.head()
df.columns
df.info()
df.shape
df.describe()
df.nunique()
# 4.Check Missing Values
df.isnull().sum()
# OR Removing duplicate records
duplicates = df.duplicated().sum()
df = df.drop_duplicates()
df['Views'] = pd.to_numeric(df['Views'], errors='coerce')
df['Likes'] = pd.to_numeric(df['Likes'], errors='coerce')

print("Cleaning Done")
# 5.Handle missing values
num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(include='object').columns

for col in num_cols:
    df[col].fillna(df[col].mean(), inplace=True)

for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Before vs After Cleaning Comparison
print("Dataset Shape After Cleaning:", df.shape)
Explanation:

This step ensures that data cleaning does not excessively reduce dataset size.
# 6.Outlier Detection
numeric_cols = df.select_dtypes(include=np.number).columns

for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df[col] = np.where(df[col] < lower, lower, df[col])
    df[col] = np.where(df[col] > upper, upper, df[col])
Explanation:

Outliers were handled using the capping method instead of removal to prevent data loss and maintain dataset integrity.lysis results.
Feature Engineering

Create new useful metrics.
# Feature Engineering
df["Popularity_Score"] = df["Views"] + df["Stream"]
Explanation:

A new feature called Popularity Score was created by combining YouTube views and Spotify streams to represent overall track popularity.
#  7.Top 10 Most Viewed Artists on YouTube
import matplotlib.pyplot as plt

# Top 10 artists by views
top_artists = df.groupby("Artist")["Views"].sum().sort_values(ascending=False).head(10)

# Plot
plt.figure(figsize=(10,5))
top_artists.plot(kind="bar")

plt.title("Top 10 Most Viewed Artists on YouTube")
plt.xlabel("Artist")
plt.ylabel("Views")

plt.tight_layout()   # Fix layout issues
plt.show()
top_artists.plot(kind="bar", color="skyblue")
plt.xticks(rotation=45)
Songs with high YouTube views generally tend to have high Spotify streams, indicating strong cross-platform popularity.
# 8.Top 10 Most Streamed Songs on Spotify
top_streams = df.sort_values("Stream", ascending=False).head(10)
top_streams = top_streams.sort_values("Stream", ascending=True)

plt.figure(figsize=(10,6))

sns.barplot(
    x="Stream",
    y="Track",
    data=top_streams,
    palette="coolwarm"
)

plt.title("Top 10 Most Streamed Songs on Spotify", fontsize=14)
plt.xlabel("Streams", fontsize=12)
plt.ylabel("Track", fontsize=12)

plt.tight_layout()
plt.show()
1.Certain artists consistently appear in the top streamed and viewed categories, suggesting strong fan engagement.

2.Some albums generate significantly higher streaming counts, indicating long-term listener interest.
# Visulaization
import matplotlib.pyplot as plt

# Top 10 viewed songs
top10 = df.sort_values(by='Views', ascending=False).head(10)

plt.figure(figsize=(10,5))
plt.bar(top10['Track'], top10['Views'])
plt.xticks(rotation=45)
plt.title("Top 10 Songs by Views")
plt.show()
# PCA
#  Principal Component Analysis (PCA)

# Remove missing values before scaling
df = df.dropna()

from sklearn.preprocessing import StandardScaler
numeric_df = df.select_dtypes(include=np.number)

scaler = StandardScaler()
df_scaled = scaler.fit_transform(numeric_df)
df_scaled = pd.DataFrame(df_scaled, columns=numeric_df.columns)

from sklearn.decomposition import PCA

pca = PCA()
pca.fit(df_scaled)

plt.plot(np.cumsum(pca.explained_variance_ratio_))
plt.xlabel("Number of Components")
plt.ylabel("Variance Explained")
plt.title("PCA Explained Variance")
plt.show()
# LDA
#Linear Discriminant Analysis (LDA)

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

y = (df["Views"] > df["Views"].mean()).astype(int)
X = df_scaled.loc[:, df_scaled.columns != "Views"]

lda = LDA(n_components=1)
X_lda = lda.fit_transform(X, y)
plt.scatter(X_lda, np.zeros_like(X_lda), c=y)
plt.title("LDA Projection")
plt.show()
# 9.Add Platform Comparison Analysis
plt.figure(figsize=(8,5))

sns.boxplot(
    data=df[["Views", "Stream"]],
    palette="Set2"
)

plt.title("Platform Engagement Comparison", fontsize=14)
plt.xlabel("Platform", fontsize=12)
plt.ylabel("Engagement Count", fontsize=12)

plt.xticks([0,1], ["YouTube Views", "Spotify Streams"])

plt.tight_layout()
plt.show()
Spotify streams and YouTube views show different engagement patterns, indicating that songs may perform differently across platforms.
# 10.Add Artist Performance Analysis

Add average streams per artist.
artist_avg = df.groupby("Artist")["Stream"].mean().sort_values(ascending=False).head(10)
artist_avg = artist_avg.sort_values()

plt.figure(figsize=(10,6))

artist_avg.plot(kind="barh", color="skyblue")

plt.title("Top 10 Artists by Average Streams", fontsize=14)
plt.xlabel("Average Streams", fontsize=12)
plt.ylabel("Artist", fontsize=12)

plt.tight_layout()
plt.show()
Insight:
Some artists maintain consistently high engagement levels across multiple tracks.
# 11.Correlation Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()
plt.figure(figsize=(12,7))

corr = df[["Views","Likes","Comments","Stream"]].corr()

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=1,
    cbar=True
)

plt.title("Platform Engagement Correlation Heatmap", fontsize=14)

plt.tight_layout()
plt.show()
The correlation heatmap shows a positive relationship between streaming metrics, suggesting that promotional success on one platform may influence performance on another.
# 12.Views vs Streams Relationship
plt.figure(figsize=(8,5))
sns.scatterplot(x="Views", y="Stream", data=df)
plt.title("YouTube Views vs Spotify Streams")
plt.show()
# 13.Most Popular Albums
top_album = df.groupby("Album")["Stream"].sum().sort_values(ascending=False).head(10)

plt.figure(figsize=(10,5))
top_album.plot(kind="bar")
plt.title("Top Albums by Spotify Streams")
plt.show()
# 14. Distribution of Spotify Streams
plt.figure(figsize=(8,5))
sns.histplot(df["Stream"], bins=30)
plt.title("Distribution of Spotify Streams")
plt.show()
Distribution analysis indicates that only a small number of tracks achieve extremely high streaming numbers, while most tracks receive moderate engagement.
# 15. KPI Metrics

Add summary metrics.
print("Total Tracks:", len(df))
print("Total Artists:", df["Artist"].nunique())
print("Average Streams:", df["Stream"].mean())
print("Average Views:", df["Views"].mean())
Explanation:

Key performance indicators (KPIs) were calculated to summarize dataset characteristics.
# 16. Add Trend Insight Visualization
plt.figure(figsize=(8,5))
sns.regplot(x="Views", y="Stream", data=df)
plt.title("Relationship Between Views and Streams")
plt.show()
# 17. Save Clean Dataset
df.to_csv("clean_spotify_youtube.csv", index=False)
# Conclusion

This analysis explored the relationship between YouTube views and Spotify streams using a structured data analytics pipeline. After performing data cleaning, preprocessing, and feature engineering, significant patterns were identified.

A strong positive correlation between views and streams highlights the importance of cross-platform promotion. PCA helped reduce dimensionality while preserving key information, and LDA enabled classification of high and low popularity tracks.

These insights can help artists and music platforms improve content strategies and audience engagement.
# Business Recommendations

Recommendations

• Artists should release music videos along with audio tracks to increase YouTube visibility.

• Cross-platform promotion strategies should be implemented to improve engagement on both Spotify and YouTube.

• Music labels should focus marketing efforts on artists who consistently achieve high streaming performance.

• Data-driven marketing can help identify high-performing tracks and target audience segments more effectively.
