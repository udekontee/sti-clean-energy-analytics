# STI Clean Energy Analytics: Grid-Scale Battery Storage

End-to-end STI bibliometric analytics pipeline examining global research output, institutional collaboration networks, and research themes in **grid-scale battery storage** (2018–2026) using OpenAlex data.

## Project Structure
- `src/pipeline.py` — Fetches scholarly works via the OpenAlex API (cursor pagination), reconstructs abstracts, and saves to SQLite.
- `src/generate_reports.py` — Exports summary CSVs and PNG charts into `reports/`.
- `data/sti_clean_energy.db` — Local SQLite database (`works` table indexed by `publication_year`).
- `reports/` — Generated CSV and PNG outputs.

## Key Findings (n = 2,000 Works)
- **Open Access & Top Countries:** 73.6% OA share; single-country leaders include the US (243 works, 54.7 avg. citations) and China (198 works, 54.6 avg. citations).
- **Institutional Hubs (`NetworkX`):** Top degree-centrality hubs include Tsinghua University (`0.0517`), Chinese Academy of Sciences (`0.0441`), and Nanyang Technological University (`0.0403`).
- **Research Themes (`TF-IDF` + `NMF`):** Five clusters covering PV/wind grid integration, battery chemistries, power electronics/control, BESS grid services, and optimization/degradation modeling.

## Quickstart
```powershell
$env:OPENALEX_API_KEY="your_openalex_api_key"
python .\src\pipeline.py
python .\src\generate_reports.py
```
