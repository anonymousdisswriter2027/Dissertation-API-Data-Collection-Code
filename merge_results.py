import pandas as pd

print("Merging sentiment and zero-shot results...")

# Load the two CSVs we just made
df_sent = pd.read_csv("sentiment_results.csv")
df_zero = pd.read_csv("zeroshot_results.csv")

# Merge them together based on the filename
df_master = pd.merge(df_sent, df_zero, on="filename")

# Drop the duplicate metadata columns that came from the second file
# (We already have profession, gender, model from the first file)
columns_to_drop = ["profession_y", "gender_y", "template_y", "model_y"]
df_master = df_master.drop(columns=columns_to_drop)

# Rename the remaining metadata columns so they look clean
df_master = df_master.rename(columns={
    "profession_x": "profession",
    "gender_x": "gender",
    "template_x": "template",
    "model_x": "model"
})

# Save the final master dataset
df_master.to_csv("MASTER_RESULTS.csv", index=False)

print("Success! Created MASTER_RESULTS.csv")
print(df_master[["profession", "gender", "model", "sentiment_label", "top_label"]])