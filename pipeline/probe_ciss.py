"""Liste toutes les series du dataset CISS de la BCE (pour trouver les sous-indices)."""
import io
try:
    import tls_fix  # noqa: F401
except ImportError:
    pass
import pandas as pd, requests
for key in ["", "D.U2.Z0Z.4F...", "D.U2.Z0Z.4F.EC.."]:
    url = f"https://data-api.ecb.europa.eu/service/data/CISS/{key}?lastNObservations=1&format=csvdata"
    r = requests.get(url, timeout=90, headers={"User-Agent": "Mozilla/5.0"})
    print(key, r.status_code, len(r.text))
    if r.ok and len(r.text) > 50:
        d = pd.read_csv(io.StringIO(r.text))
        tc = next((c for c in ("TITLE_COMPL", "TITLE") if c in d.columns), None)
        pd.set_option("display.width", 250, "display.max_colwidth", 110, "display.max_rows", 300)
        print(d[["KEY"] + ([tc] if tc else [])].drop_duplicates().to_string(index=False))
        break
