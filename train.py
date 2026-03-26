import pandas as pd
import json
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle

with open("main_df.pkl", "rb") as f:
    main_df = pickle.load(f)
main_df = main_df.drop(columns=["merchant_nm"])

with open("mapa.json", "r", encoding="utf-8") as f:
    mcc_map = json.load(f)
mcc_map = {int(k): v for k, v in mcc_map.items()}


def map_mcc_codes(value):
    if pd.isna(value):
        return []

    result = []

    for item in str(value).split("|"):
        item = str(item).strip()

        if item == "" or item.lower() in {"nan", "none", "null"}:
            continue

        try:
            code = int(float(item))
            result.append(mcc_map.get(code, "unknown"))
        except (ValueError, TypeError):
            result.append("unknown")

    return result

main_df["mcc_codes_agg"] = main_df["mcc_codes"].apply(map_mcc_codes)


main_df["mcc_string"] = main_df["mcc_codes"].apply(
    lambda x: " ".join(map(str, x))
)

vectorizer = TfidfVectorizer(norm="l1")
X = vectorizer.fit_transform(main_df["mcc_string"])

with open("tfidf.pkl", "wb") as f:
    pickle.dump(vectorizer, f)