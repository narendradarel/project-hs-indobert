import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # aman dijalankan dari mana pun
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from preprocess import clean_text

os.makedirs("data/processed", exist_ok=True)
os.makedirs("reports", exist_ok=True)

df = pd.read_csv("data/data.csv", encoding="latin1")
assert {"Tweet", "HS"} <= set(df.columns)
assert set(df["HS"].unique()) <= {0, 1}
df["id"] = range(len(df))                 # nomor baris asli, untuk penelusuran
df["text"] = df["Tweet"].apply(clean_text)

audit = {"baris_awal": len(df),
         "tweet_kosong_setelah_dibersihkan": int((df["text"] == "").sum())}
work = df[df["text"] != ""].copy()

# Teks sama tetapi label berbeda: buang semuanya
key = work["text"].str.lower()
conflict = work.groupby(key)["HS"].transform("nunique") > 1
audit["baris_label_bertentangan"] = int(conflict.sum())
work[conflict].to_csv("reports/label_bertentangan.csv", index=False)
work = work[~conflict]

# Teks sama dan label sama: simpan satu
before = len(work)
work = work[~work["text"].str.lower().duplicated()]
audit["duplikat_dibuang"] = before - len(work)
audit["baris_akhir"] = len(work)
print(audit)
pd.Series(audit).to_csv("reports/audit_data.csv", header=["jumlah"])

work = work[["id", "Tweet", "text", "HS"]]
train_df, temp_df = train_test_split(work, test_size=0.20, random_state=42,
                                     stratify=work["HS"])
valid_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42,
                                     stratify=temp_df["HS"])
for name, part in [("train", train_df), ("valid", valid_df), ("test", test_df)]:
    part.to_csv(f"data/processed/{name}.csv", index=False, encoding="utf-8")
    print(name, len(part), part["HS"].value_counts().to_dict())

# Grafik untuk laporan
df["HS"].value_counts().sort_index().plot(kind="bar", rot=0,
    title="Distribusi label HS", xlabel="HS (0=Non-Hate, 1=Hate)", ylabel="Jumlah")
plt.tight_layout(); plt.savefig("reports/distribusi_hs.png", dpi=150); plt.close()

df["jumlah_kata"] = df["text"].str.split().str.len()
for label in (0, 1):
    plt.hist(df.loc[df["HS"] == label, "jumlah_kata"], bins=30, alpha=0.6,
             label=f"HS={label}")
plt.title("Panjang tweet per label"); plt.xlabel("Jumlah kata"); plt.legend()
plt.tight_layout(); plt.savefig("reports/panjang_tweet.png", dpi=150); plt.close()

print("\nSELESAI. Cek folder data/processed dan reports.")
