# Part A – Data Understanding & Exploration
# 1. Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (8,5)

# 2. Load Dataset
df = pd.read_csv(path + r"\Spotify_Youtube.csv", encoding="ISO-8859-1")

# 3. Data Exploration(View Dataset)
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
# 5.Handle missing values
num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(include='object').columns

for col in num_cols:
    df[col].fillna(df[col].mean(), inplace=True)

for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

# 6.Outlier Detection
numeric_cols = df.select_dtypes(include=np.number).columns

for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df = df[(df[col] >= lower) & (df[col] <= upper)]

Create new useful metrics.
df["Popularity_Score"] = df["Views"] + df["Stream"]

#  7.Top 10 Most Viewed Artists on YouTube
top_artists = df.groupby("Artist")["Views"].sum().sort_values(ascending=False).head(10)

plt.figure(figsize=(10,5))
top_artists.plot(kind="bar")
plt.title("Top 10 Most Viewed Artists on YouTube")
plt.ylabel("Views")
plt.xlabel("Artist")
plt.show()

# 8.Top 10 Most Streamed Songs on Spotify
top_streams = df.sort_values("Stream", ascending=False).head(10)

plt.figure(figsize=(10,5))
sns.barplot(x="Stream", y="Track", data=top_streams)
plt.title("Top 10 Most Streamed Songs on Spotify")
plt.show()

# 9.Add Platform Comparison Analysis
plt.figure(figsize=(8,5))
sns.boxplot(data=df[["Views","Stream"]])
plt.title("Platform Engagement Comparison")
plt.show()
# 10.Add Artist Performance Analysis

Add average streams per artist.
artist_avg = df.groupby("Artist")["Stream"].mean().sort_values(ascending=False).head(10)

plt.figure(figsize=(10,5))
artist_avg.plot(kind="bar")
plt.title("Top Artists by Average Streams")
plt.show()

# 11.Correlation Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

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
# 15. KPI Metrics

Add summary metrics.
print("Total Tracks:", len(df))
print("Total Artists:", df["Artist"].nunique())
print("Average Streams:", df["Stream"].mean())
print("Average Views:", df["Views"].mean())

# 16. Add Trend Insight Visualization
plt.figure(figsize=(8,5))
sns.regplot(x="Views", y="Stream", data=df)
plt.title("Relationship Between Views and Streams")
plt.show()
# 17. Save Clean Dataset
df.to_csv("clean_spotify_youtube.csv", index=False)
