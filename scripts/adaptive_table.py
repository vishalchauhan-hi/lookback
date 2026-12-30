"""All results of the adaptive experiment as one table."""

import csv, json

w = csv.writer(open("results/adaptive_results.csv", "w"))
w.writerow("test_set condition policy measure mean ci_low ci_high seed17 seed29 seed43".split())
for s in ("test", "fresh"):
    for c, v in json.load(open(f"results/adaptive_{s}.json")).items():
        if c == "cutoffs":
            continue
        for n, p in v["policy"].items():
            for k, x in p.items():
                e = x["seeds"]
                w.writerow([s, c, n, k, x["mean"], *x["ci"], *(e if len(e) == 3 else [*e, ""])])
        for n, x in v["calibration"].items():
            w.writerow([s, c, n, "calibration_error", x] + [""] * 5)
