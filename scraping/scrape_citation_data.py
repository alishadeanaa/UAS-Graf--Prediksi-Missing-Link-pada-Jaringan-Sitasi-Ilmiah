#!/usr/bin/env python3
"""
Scraping saja: paper + sitasi (edges) dari OpenAlex. Tanpa graf & analisis.
Bisa dijalankan BERKALA: progres disimpan, run berikutnya melanjutkan dari halaman terakhir.

Colab:
  !pip install -q requests pandas
  !python scrape_citation_data.py --query "natural language processing" --n-papers 1000
  # opsional (lebih cepat & kuota lebih besar): --api-key KEY  atau env OPENALEX_API_KEY
  # ambil key gratis di https://openalex.org/settings/api

Catatan OpenAlex:
  - Tanpa API key: paging pakai page=1,2,3,... (maks 10.000 hasil), kuota harian kecil & dibagi per IP.
  - Dengan API key: paging pakai cursor (tanpa batas 10.000), kuota sendiri.
  - Kalau kuota habis (HTTP 429/401), skrip berhenti, data tersimpan; jalankan lagi nanti -> lanjut.

Output (folder data_scrape/):
  papers.csv        -> id, doi, title, year, cited_by_count, topic, subfield, abstract
  edges.csv         -> source, target  (source mengutip target, keduanya ada di dataset)
  raw_openalex.json -> semua data mentah yang sudah terkumpul
  state.json        -> posisi paging terakhir (untuk resume)
"""
import argparse
import json
import os
import time

import pandas as pd
import requests

URL = "https://api.openalex.org/works"
MAX_PAGE_RESULTS = 10000  # batas paging page= di OpenAlex


class StopScrape(Exception):
    pass


def get(params, retries=6):
    for i in range(retries):
        try:
            r = requests.get(URL, params=params, timeout=60)
        except requests.RequestException as e:
            print(f"[!] koneksi gagal ({e}), coba lagi...")
            time.sleep(2 ** i)
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in (500, 502, 503, 504):
            time.sleep(2 ** i)
            continue
        if r.status_code == 429 and i < 2:
            time.sleep(2 ** i)  # bisa jadi rate limit per detik, coba sebentar
            continue
        raise StopScrape(f"HTTP {r.status_code}: {r.text[:300]}")
    raise StopScrape("gagal setelah beberapa percobaan")


def abstract(idx):
    if not idx:
        return ""
    w = {}
    for word, pos in idx.items():
        for p in pos:
            w[p] = word
    return " ".join(w[i] for i in sorted(w))


def load_json(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def write_csv(works, outdir):
    ids = {w["id"] for w in works}
    rows, edges = [], []
    for w in works:
        pt = w.get("primary_topic") or {}
        rows.append({
            "id": w["id"],
            "doi": (w.get("doi") or "").replace("https://doi.org/", ""),
            "title": w.get("title") or "",
            "year": w.get("publication_year"),
            "cited_by_count": w.get("cited_by_count"),
            "topic": pt.get("display_name"),
            "subfield": (pt.get("subfield") or {}).get("display_name"),
            "abstract": abstract(w.get("abstract_inverted_index")),
        })
        edges += [(w["id"], r) for r in (w.get("referenced_works") or []) if r in ids and r != w["id"]]

    pd.DataFrame(rows).drop_duplicates("id").to_csv(
        os.path.join(outdir, "papers.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(edges, columns=["source", "target"]).drop_duplicates().to_csv(
        os.path.join(outdir, "edges.csv"), index=False)
    return len(rows), len(edges)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", default="natural language processing")
    ap.add_argument("--n-papers", type=int, default=1000)
    ap.add_argument("--year-from", type=int, default=2015)
    ap.add_argument("--year-to", type=int, default=2026)
    ap.add_argument("--api-key", default=os.environ.get("OPENALEX_API_KEY", ""))
    ap.add_argument("--mailto", default="")
    # default: simpan di folder yang sama dengan skrip ini
    ap.add_argument("--outdir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--reset", action="store_true", help="hapus progres lama, mulai dari awal")
    a, _ = ap.parse_known_args()
    os.makedirs(a.outdir, exist_ok=True)

    raw_path = os.path.join(a.outdir, "raw_openalex.json")
    state_path = os.path.join(a.outdir, "state.json")
    job = {"query": a.query, "year_from": a.year_from, "year_to": a.year_to}
    mode = "cursor" if a.api_key else "page"

    state = {} if a.reset else load_json(state_path, {})
    works = [] if a.reset else load_json(raw_path, [])
    if state.get("job") not in (None, job):
        raise SystemExit("[!] Folder output berisi scraping dengan query/tahun berbeda. "
                         "Pakai --outdir lain atau --reset.")
    if state.get("mode") != mode:  # ganti mode (mis. baru dapat API key): ulang paging, data lama tetap
        state = {"job": job, "mode": mode, "page": 1, "cursor": "*", "done": False}
    seen = {w["id"] for w in works}
    print(f"[i] mode={mode}, sudah terkumpul {len(works)} paper, target {a.n_papers}")

    params = {
        "search": a.query,
        "filter": f"publication_year:{a.year_from}-{a.year_to},has_references:true",
        "sort": "cited_by_count:desc",
        "per-page": 200,
        "select": "id,doi,title,publication_year,cited_by_count,referenced_works,"
                  "primary_topic,abstract_inverted_index",
    }
    if a.api_key:
        params["api_key"] = a.api_key
    if a.mailto:
        params["mailto"] = a.mailto

    stop_reason = None
    try:
        while len(works) < a.n_papers and not state["done"]:
            if mode == "cursor":
                params["cursor"] = state["cursor"]
            else:
                if state["page"] * params["per-page"] > MAX_PAGE_RESULTS:
                    stop_reason = "batas 10.000 hasil tanpa API key tercapai (pakai --api-key untuk lebih)"
                    break
                params["page"] = state["page"]

            d = get(params)
            res = d.get("results") or []
            new = [w for w in res if w["id"] not in seen]
            works += new
            seen.update(w["id"] for w in new)

            if mode == "cursor":
                nxt = (d.get("meta") or {}).get("next_cursor")
                state["cursor"] = nxt
                state["done"] = not nxt or not res
            else:
                state["page"] += 1
                state["done"] = len(res) < params["per-page"]

            save_json(raw_path, works)
            save_json(state_path, state)
            print(f"... {len(works)} paper (+{len(new)})")
            time.sleep(0.15)
    except StopScrape as e:
        stop_reason = str(e)
    except KeyboardInterrupt:
        stop_reason = "dihentikan manual"

    n_rows, n_edges = write_csv(works[:a.n_papers], a.outdir)
    print(f"[OK] {n_rows} paper, {n_edges} sitasi internal -> {a.outdir}/")
    if stop_reason:
        print(f"[!] Berhenti: {stop_reason}")
        print("    Progres tersimpan. Jalankan perintah yang sama lagi nanti untuk melanjutkan.")
    elif state["done"] and len(works) < a.n_papers:
        print("[i] Hasil pencarian sudah habis.")


if __name__ == "__main__":
    main()
