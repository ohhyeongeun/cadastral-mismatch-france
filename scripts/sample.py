"""Draw the commune sample. Rule in PLAN.md; uses no building information."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from common import DATA, T0, T1, WORKERS, cad_url, request

SEED = 20261229
MAINLAND = ["11", "24", "27", "28", "32", "44", "52", "53", "75", "76", "84", "93"]
STRATA = {"rural": (500, 3000), "urban": (8000, 50000)}


def available(insee):
    urls = [cad_url(T0, insee, x) for x in ("batiments", "parcelles", "communes")] + [cad_url(T1, insee, "batiments")]
    return all(request(u, rng=(0, 0))[0] != 404 for u in urls)


def pick(job):
    """First commune of the seeded order whose files exist in both snapshots."""
    name, g = job
    for _, c in g.iterrows():
        if available(c.insee):
            return dict(insee=c.insee, stratum=name, dep=c.dep, region=c.region,
                        population=int(c.population), surface_ha=c.surface_ha)
        print("skipped, file missing in a snapshot:", c.insee)


if __name__ == "__main__":
    f = DATA / "frame.csv.gz"
    if not f.exists():
        u = "https://geo.api.gouv.fr/communes?fields=code,population,surface,codeDepartement,codeRegion&format=json"
        d = pd.DataFrame(json.loads(request(u)[2]))[["code", "population", "surface", "codeDepartement", "codeRegion"]]
        d.columns = ["insee", "population", "surface_ha", "dep", "region"]
        d.sort_values("insee").to_csv(f, index=False)
    d = pd.read_csv(f, dtype={"insee": str, "dep": str, "region": str})
    d = d[d.region.isin(MAINLAND) & (d.dep != "90")]
    rng = np.random.default_rng(SEED)
    jobs = []
    for reg in MAINLAND:
        r = d[d.region == reg]
        # A department must hold both strata; every such department is equally likely.
        ok = sorted(x for x, g in r.groupby("dep") if all(g.population.between(*b).any() for b in STRATA.values()))
        dep = str(rng.choice(ok))
        for name, b in STRATA.items():
            g = r[(r.dep == dep) & r.population.between(*b)].sort_values("insee")
            jobs.append((name, g.iloc[rng.permutation(len(g))]))
    with ThreadPoolExecutor(WORKERS) as ex:
        s = pd.DataFrame(list(ex.map(pick, jobs)))
    s.to_csv(DATA / "sample.csv", index=False)
    print(s.to_string())
