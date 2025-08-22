import pandas as pd
from datetime import timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import kurtosis
import matplotlib.dates as mdates  # <-- added
from matplotlib.ticker import NullFormatter

# Load the CSV file
df = pd.read_csv("Bitcoin-price-USD.csv")

# Ensure 'Date' is in datetime format and sort by date
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")

# Ensure 'Price' column exists
if "Price" not in df.columns:
    raise ValueError("CSV must contain a 'Price' column.")

# Set 'Date' as index
df = df.set_index("Date")

# Reindex to include all days and forward-fill missing prices
df = df.asfreq("D", method="ffill")

# Calculate daily returns (percentage change)
df["Daily_Return_%"] = df["Price"].pct_change() * 100
# Drop NaN values (first row will be NaN due to pct_change)
df = df.dropna()

# Calculate upward and downward volatility
positive_returns = df[df["Daily_Return_%"] > 0]["Daily_Return_%"]
negative_returns = df[df["Daily_Return_%"] < 0]["Daily_Return_%"]
upward_volatility = positive_returns.std()
downward_volatility = negative_returns.std()
volatility_ratio = (
    upward_volatility / downward_volatility
    if downward_volatility != 0
    else float("inf")
)

# Print volatility metrics
print(f"Upward Volatility (Std Dev of Positive Returns): {upward_volatility:.2f}%")
print(f"Downward Volatility (Std Dev of Negative Returns): {downward_volatility:.2f}%")
print(f"Upward/Downward Volatility Ratio: {volatility_ratio:.2f}")

# Calculate kurtosis of daily returns (Fisher definition, normal = 0)
daily_kurtosis = kurtosis(df["Daily_Return_%"], fisher=True)
print(f"Kurtosis of Daily Returns: {daily_kurtosis:.2f}")

# --- Existing 4-Year Returns Calculation ---
returns = []
for start_date in df.index:
    end_date = start_date + timedelta(days=4 * 365)  # Approx 4 years
    if end_date in df.index:
        start_price = df.loc[start_date, "Price"]
        end_price = df.loc[end_date, "Price"]
        if start_price == 0:
            continue
        simple_return = round(((end_price / start_price) - 1) * 100, 2)
        annualized_return = round(((end_price / start_price) ** (1 / 4) - 1) * 100, 2)
        returns.append(
            {
                "Start_Date": start_date,
                "End_Date": end_date,
                "Start_Price": start_price,
                "End_Price": end_price,
                "Simple_Return_%": simple_return,
                "Annualized_Return_%": annualized_return,
            }
        )

# Convert to DataFrame
returns_df = pd.DataFrame(returns)

# Print 4-year returns
print(returns_df.head())

# Save to CSV
returns_df.to_csv("bitcoin_4year_returns.csv", index=False)

# Create figure with three subplots
fig, (ax1, ax2, ax3) = plt.subplots(
    3, 1, figsize=(12, 14), gridspec_kw={"height_ratios": [1, 1, 1]}
)

# Plot 1: Histogram of all daily returns with KDE
sns.histplot(df["Daily_Return_%"], bins=50, kde=True, color="blue", ax=ax1)
ax1.set_xlabel("Daily Return (%)")
ax1.set_ylabel("Frequency")
ax1.set_title(f"Distribution of Bitcoin Daily Returns (Kurtosis: {daily_kurtosis:.2f})")
ax1.set_xlim(-50, 50)  # Limit x-axis for readability
ax1.grid(True)

# Plot 2: Histograms of positive and negative daily returns
sns.histplot(
    positive_returns, bins=25, kde=True, color="green", label="Positive Returns", ax=ax2
)
sns.histplot(
    negative_returns, bins=25, kde=True, color="red", label="Negative Returns", ax=ax2
)
ax2.set_xlabel("Daily Return (%)")
ax2.set_ylabel("Frequency")
ax2.set_title(
    f"Positive vs Negative Returns (Up/Down Volatility Ratio: {volatility_ratio:.2f})"
)
ax2.set_xlim(-50, 50)  # Match x-axis for comparison
ax2.legend()
ax2.grid(True)

# Plot 3: 4-year annualized returns
ax3.plot(returns_df["End_Date"], returns_df["Annualized_Return_%"], color="blue")
ax3.set_xlabel("End Date")
ax3.set_ylabel("Annualized Return (%)")
ax3.set_title("Bitcoin 4-Year Annualized Returns")
ax3.set_ylim(0, 250)
ax3.grid(True)

# --- cleaner x-axis: years as majors, months as minors ---
ax3.xaxis.set_major_locator(mdates.YearLocator())
ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax3.xaxis.set_minor_locator(mdates.MonthLocator())
ax3.xaxis.set_minor_formatter(NullFormatter())
# ax3.xaxis.set_minor_formatter(mdates.DateFormatter('%b'))
ax3.tick_params(axis="x", which="major", labelrotation=45, labelsize=10, pad=6)
ax3.grid(True, which="minor", axis="x", alpha=0.25)
ax3.grid(True, which="major", axis="x", alpha=0.5)

# Adjust layout
plt.tight_layout()
fig.subplots_adjust(hspace=0.3)  # 0.2–0.5 is a nice range
plt.show()
