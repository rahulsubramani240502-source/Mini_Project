"""import numpy as np  
import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import streamlit as st

df=pd.read_csv('sales_data.csv')
df.head()

df.drop_duplicates(inplace=True)
df["Date"] = pd.to_datetime(df["Date"])
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df.dropna(inplace=True)

print(df['Date'], df['Price'], df['Quantity'])

df["Revenue"] = df["Price"] * df["Quantity"]
df["Month"] = df["Date"].dt.month
df["Quarter"] = df["Date"].dt.quarter
df["Year"] = df["Date"].dt.year

print(df['Revenue'], df['Month'], df['Quarter'], df['Year'])

df.describe()
df.groupby("Product")["Revenue"].sum().sort_values(ascending=False)
df.groupby("Region")["Revenue"].sum()

df.groupby("Month")["Revenue"].sum().plot(kind="bar")
plt.title("Monthly Revenue")
plt.show()

monthly = df.groupby("Month")["Revenue"].sum()

daily = df.groupby("Date")["Revenue"].sum()
daily.plot()

df["DayIndex"] = (df["Date"] - df["Date"].min()).dt.days
X = df[["DayIndex"]]
y = df["Revenue"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

st.title("Sales Dashboard")
st.line_chart(df.groupby("Date")["Revenue"].sum())
st.bar_chart(df.groupby("Product")["Revenue"].sum())

#Bar Chart → Revenue by Region
region_sales = df.groupby("Region")["Revenue"].sum().sort_values()

region_sales.plot(kind="bar", color="skyblue")
plt.title("Revenue by Region")
plt.xlabel("Region")
plt.ylabel("Revenue")
plt.xticks(rotation=0)
plt.show()

#Line Chart → Monthly Sales Trend
df["Date"] = pd.to_datetime(df["Date"])
df["Month"] = df["Date"].dt.to_period("M")

monthly_sales = df.groupby("Month")["Revenue"].sum()

monthly_sales.plot(kind="line", marker="o")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.grid()
plt.show()

#Heatmap → Product vs Region Sales

pivot = df.pivot_table(
    index="Product",
    columns="Region",
    values="Revenue",
    aggfunc="sum",
    fill_value=0
)

plt.figure(figsize=(8,5))
sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlGnBu")
plt.title("Product vs Region Sales Heatmap")
plt.show()

#Pie Chart → Category Contribution
category_sales = df.groupby("Category")["Revenue"].sum()

plt.figure(figsize=(6,6))
plt.pie(category_sales, labels=category_sales.index, autopct="%1.1f%%")
plt.title("Category Contribution to Sales")
plt.show()

#Forecast Plot → Actual vs Predicted Sales

plt.figure(figsize=(10,5))

plt.plot(y_test.values, label="Actual Sales", marker="o")
plt.plot(predictions, label="Predicted Sales", marker="x")

plt.title("Actual vs Predicted Sales")
plt.xlabel("Time")
plt.ylabel("Revenue")
plt.legend()
plt.show()"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
import streamlit as st
import plotly.express as px


df = pd.read_csv("traffic_data.csv")
df.head()

df["vehicle_count"] = df["vehicle_count"]
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["hour"] = df["timestamp"].dt.hour
df["day"] = df["timestamp"].dt.day_name()
df.drop_duplicates(inplace=True)
df["weather"] = df["weather"].str.strip()

df["traffic_intensity"] = df["vehicle_count"] / df["avg_speed"]
df["peak_hour"] = df["hour"].apply(lambda x: 1 if x in [8,9,17,18] else 0)
df["weather_encoded"] = df["weather"].map({"Clear":0, "Fog":1, "Rain":2})
df["risk"] = df["accident_occurred"]


hourly_traffic = df.groupby("hour")["vehicle_count"].mean()

plt.plot(hourly_traffic)
plt.title("Traffic Volume by Hour")
plt.xlabel("Hour")
plt.ylabel("Vehicle Count")
plt.show()


sns.barplot(x="location", y="vehicle_count", data=df)
plt.xticks(rotation=45)
plt.title("Congestion by Location")
plt.show()


pivot = df.pivot_table(values="accident_occurred",
                       index="location",
                       columns="weather",
                       aggfunc="mean")

sns.heatmap(pivot, annot=True, cmap="Reds")
plt.title("Accident Risk by Location & Weather")
plt.show()


features = ["vehicle_count", "avg_speed", "hour", "weather_encoded"]

X = df[features]
y = df["risk"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

model = DecisionTreeClassifier(max_depth=5)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

df["risk_score"] = model.predict_proba(X)[:,1]


st.title("🚦 Smart Traffic Dashboard")

location = st.selectbox("Select Location", df["location"].unique())
filtered = df[df["location"] == location]

st.metric("Avg Traffic", filtered["vehicle_count"].mean())
st.metric("Accident Rate", filtered["accident_occurred"].mean())

hourly = filtered.groupby("hour")["vehicle_count"].mean().reset_index()

fig1 = px.line(hourly, x="hour", y="vehicle_count", title="Traffic vs Time")
st.plotly_chart(fig1)

fig2 = px.bar(filtered, x="weather", y="vehicle_count", color="weather")
st.plotly_chart(fig2)

