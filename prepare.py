import ast
from pathlib import Path
import pandas as pd
import torch

folder = next(Path("data").rglob("big_matrix.csv")).parent
cols = ["user_id", "video_id", "play_duration", "video_duration", "watch_ratio"]

big = pd.read_csv(folder / "big_matrix.csv", usecols=cols)
small = pd.read_csv(folder / "small_matrix.csv", usecols=cols)

# Paper definition: sum of play_duration per (user, video) / video_duration >= 2
def liked_pairs(df):
    g = df.groupby(["user_id", "video_id"], as_index=False).agg(
        total_play=("play_duration", "sum"),
        dur=("video_duration", "first"),
    )
    g["ratio"] = g["total_play"] / g["dur"]
    return g[g["ratio"] >= 2.0][["user_id", "video_id"]].drop_duplicates()

train = liked_pairs(big)
test  = liked_pairs(small)

# Never train on any (user, video) that appears in the small matrix at all
def key(df):
    return df.user_id * 100_000 + df.video_id

train = train[~key(train).isin(key(small))]

cat = pd.read_csv(folder / "item_categories.csv")
feats = cat.feat.map(ast.literal_eval)

n_users = int(max(big.user_id.max(), small.user_id.max())) + 1
n_items = int(max(big.video_id.max(), small.video_id.max(), cat.video_id.max())) + 1
n_cats = max(max(f) for f in feats if f) + 1

categories = torch.zeros(n_items, n_cats)
for video, f in zip(cat.video_id, feats):
    categories[video, f] = 1.0

torch.save({
    "train": torch.tensor(train.to_numpy()),
    "test": torch.tensor(test.to_numpy()),
    "test_videos": torch.tensor(small.video_id.unique()),
    "categories": categories,
    "n_users": n_users,
    "n_items": n_items,
}, "prepared.pt")

print("Users:", n_users, "Videos:", n_items, "Categories:", n_cats)
print("Training likes:", len(train))
print("Test likes:", len(test))