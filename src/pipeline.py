import os, time, sqlite3, requests, pandas as pd, networkx as nx
from itertools import combinations
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

API_KEY = os.getenv("OPENALEX_API_KEY", "").strip()
QUERY = "grid scale battery storage"
MAX_RECORDS = 2000
DB_PATH = "data/sti_clean_energy.db"

def reconstruct_abstract(inv):
    if not inv: return ""
    words = [(pos, w) for w, positions in inv.items() for pos in positions]
    words.sort(key=lambda x: x[0])
    return " ".join(w for _, w in words)

def fetch_openalex_works(query, max_records=2000, api_key=""):
    url = "https://api.openalex.org/works"
    params = {"search": query, "filter": "from_publication_date:2018-01-01,has_abstract:true", "per-page": 200, "cursor": "*"}
    if api_key: params["api_key"] = api_key
    records = []
    while len(records) < max_records:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])
        if not results: break
        for item in results:
            authors = [a.get("author", {}).get("display_name") for a in item.get("authorships", []) if a.get("author", {}).get("display_name")]
            insts, countries = set(), set()
            for a in item.get("authorships", []):
                for inst in a.get("institutions", []):
                    if inst.get("display_name"): insts.add(inst["display_name"])
                    if inst.get("country_code"): countries.add(inst["country_code"])
            records.append({
                "openalex_id": item.get("id"), "doi": item.get("doi"), "title": item.get("title"),
                "publication_year": item.get("publication_year"), "cited_by_count": item.get("cited_by_count", 0),
                "is_oa": int(item.get("open_access", {}).get("is_oa", False)),
                "authors": "; ".join(authors), "institutions": "; ".join(sorted(insts)),
                "countries": "; ".join(sorted(countries)), "abstract": reconstruct_abstract(item.get("abstract_inverted_index"))
            })
            if len(records) >= max_records: break
        print(f"Fetched {len(records)} records...")
        nxt = data.get("meta", {}).get("next_cursor")
        if not nxt: break
        params["cursor"] = nxt
        time.sleep(0.15)
    return pd.DataFrame(records)

def save_and_inspect_sqlite(df, db_path):
    conn = sqlite3.connect(db_path)
    df.to_sql("works", conn, if_exists="replace", index=False)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_year ON works(publication_year);")
    conn.commit()
    total = pd.read_sql("SELECT COUNT(*) AS n FROM works", conn)["n"].iloc[0]
    years = pd.read_sql("SELECT MIN(publication_year) AS min_yr, MAX(publication_year) AS max_yr FROM works", conn)
    non_empty_abs = pd.read_sql("SELECT COUNT(*) AS n FROM works WHERE TRIM(abstract) != ''", conn)["n"].iloc[0]
    oa_share = pd.read_sql("SELECT ROUND(AVG(is_oa) * 100, 1) AS pct FROM works", conn)["pct"].iloc[0]
    top_countries = pd.read_sql("""
        SELECT countries, COUNT(*) AS works_cnt, ROUND(AVG(cited_by_count), 1) AS avg_citations
        FROM works WHERE countries != '' GROUP BY countries ORDER BY works_cnt DESC LIMIT 5
    """, conn)
    conn.close()
    print(f"\nSaved {total} works to {db_path} | Years: {years['min_yr'].iloc[0]}-{years['max_yr'].iloc[0]} | Abstracts: {non_empty_abs} | OA: {oa_share}%")
    print(top_countries.to_string(index=False))

def build_institution_network(df):
    G = nx.Graph()
    for inst_str in df["institutions"].dropna():
        insts = sorted({i.strip() for i in inst_str.split(";") if i.strip()})
        if len(insts) > 1:
            for u, v in combinations(insts, 2):
                if G.has_edge(u, v): G[u][v]["weight"] += 1
                else: G.add_edge(u, v, weight=1)
    top_hubs = sorted(nx.degree_centrality(G).items(), key=lambda x: x[1], reverse=True)[:10]
    print("\n--- Top 10 Institutional Hubs ---")
    for inst, score in top_hubs:
        print(f"{inst}: {score:.4f}")

def run_topic_modeling(df, n_topics=5):
    texts = df["abstract"].fillna("")
    vec = TfidfVectorizer(max_df=0.85, min_df=5, stop_words="english", max_features=3000)
    tfidf = vec.fit_transform(texts)
    nmf = NMF(n_components=n_topics, random_state=42).fit(tfidf)
    terms = vec.get_feature_names_out()
    print(f"\n--- Top {n_topics} Research Themes ---")
    for idx, comp in enumerate(nmf.components_):
        print(f"Topic {idx+1}: {', '.join(terms[i] for i in comp.argsort()[:-9:-1])}")

if __name__ == "__main__":
    df_works = fetch_openalex_works(QUERY, MAX_RECORDS, API_KEY)
    save_and_inspect_sqlite(df_works, DB_PATH)
    build_institution_network(df_works)
    run_topic_modeling(df_works, n_topics=5)
