import pandas as pd

df = pd.read_csv("grouped_results_revised/revised_split.csv")

summary = df.groupby("label").agg(
    Images=("label", "size"),
    Source_Groups=("group", "nunique")
)

summary["Test_Images"] = (
    df[df["partition"] == "held_out_test"]
    .groupby("label").size()
    .reindex(summary.index, fill_value=0)
)

summary.loc["Total"] = summary.sum()

print("\nREVISED TABLE 1")
print(summary.to_string())

print("\nPARTITION SUMMARY")
print(df.groupby("partition").agg(
    Images=("label", "size"),
    Groups=("group", "nunique")
))

dev = set(df[df["partition"] == "development"]["group"])
test = set(df[df["partition"] == "held_out_test"]["group"])

print("\nOverlapping groups:", len(dev & test))