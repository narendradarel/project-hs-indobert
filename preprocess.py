import re

def clean_text(text):
    """Dipakai SAMA PERSIS saat menyiapkan data dan saat prediksi di dashboard."""
    text = str(text)
    text = re.sub(r"(\\x[0-9a-fA-F]{2})+", " ", text)   # sisa emoji, mis. \xf0\x9f
    text = text.replace("\\n", " ")                     # tulisan \n di dalam tweet
    text = re.sub(r"https?://\S+|@\w+", " ", text)      # URL dan mention asli
    text = re.sub(r"\b(USER|URL|RT)\b", " ", text)      # placeholder dataset
    return re.sub(r"\s+", " ", text).strip()
