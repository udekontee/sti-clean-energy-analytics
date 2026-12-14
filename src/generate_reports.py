import os, sqlite3, pandas as pd, networkx as nx, matplotlib.pyplot as plt
from itertools import combinations
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

os.makedirs("reports", exist_ok=True)
conn = sqlite3.connect("data/sti_clean_energy.db")
df = pd.read_sql("SELECT * FROM works", conn)
conn.close()

yearly = df.groupby("publication_year", as_index=False).agg(
    works=("openalex_id", "count"),
    avg_citations=("cited_by_count", "mean"),
    oa_share_pct=("is_oa", lambda s: round(s.mean() * 100, 1))
)
yearly.to_csv("reports/yearly_trends.csv", index=False)

plt.figure(figsize=(8, 4.5))
plt.bar(yearly["publication_year"].astype(str), yearly["works"], color="#1f6f8b")
plt.title("Grid-Scale Battery Storage Publications by Year (2018-2026)")
plt.xlabel("Publication Year")
plt.ylabel("Number of Works")
plt.tight_layout()
plt.savefig("reports/yearly_publications.png", dpi=200)
plt.close()

G = nx.Graph()
for inst_str in df["institutions"].dropna():
    insts = sorted({i.strip() for i in inst_str.split(";") if i.strip()})
    for u, v in combinations(insts, 2):
        if G.has_edge(u, v):
            G[u][v]["weight"] += 1
        else:
            G.add_edge(u, v, weight=1)

hubs = pd.DataFrame(
    sorted(nx.degree_centrality(G).items(), key=lambda x: x[1], reverse=True)[:15],
    columns=["institution", "degree_centrality"]
)
hubs.to_csv("reports/top_institution_hubs.csv", index=False)

top10 = hubs.head(10).iloc[::-1]
plt.figure(figsize=(9, 5))
plt.barh(top10["institution"], top10["degree_centrality"], color="#2a9d8f")
plt.title("Top 10 Institutional Collaboration Hubs (Degree Centrality)")
plt.xlabel("Degree Centrality")
plt.tight_layout()
plt.savefig("reports/top_institution_hubs.png", dpi=200)
plt.close()

vec = TfidfVectorizer(max_df=0.85, min_df=5, stop_words="english", max_features=3000)
tfidf = vec.fit_transform(df["abstract"].fillna(""))
nmf = NMF(n_components=5, random_state=42).fit(tfidf)
terms = vec.get_feature_names_out()
topics = pd.DataFrame([
    {"topic": f"Topic {i+1}", "top_terms": ", ".join(terms[j] for j in comp.argsort()[:-9:-1])}
    for i, comp in enumerate(nmf.components_)
])
topics.to_csv("reports/nmf_research_themes.csv", index=False)
print("Exported CSVs and PNG charts to reports/")
