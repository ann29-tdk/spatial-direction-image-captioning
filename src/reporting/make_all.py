import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT, RAW = ROOT / "outputs", ROOT / "results" / "raw"
MODELS, SPICE = OUT / "4_analysis_models.txt", OUT / "4_analysis_spice.txt"
MECHANISM, FULL, EXTRA = (OUT / f"4_analysis_controls_{k}.txt" for k in ("mechanism", "full", "extra_seeds"))
PHOTOS = [OUT / f"5_whatsup_{k}.txt" for k in "ab"]
TRIALS = [OUT / "1_features.txt", OUT / "3_studies_trials.txt"]


def run(script, *args):
    env = {**os.environ, "PYTHONPATH": str(HERE)}
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)], check=True, stdout=subprocess.DEVNULL, env=env)


def tables(folder):
    folder.mkdir(parents=True, exist_ok=True)
    run("tables.py", "metric", folder / "metric.tex", "--logs", RAW / "metric_study.json", RAW / "metric_spice_parts.json")
    run("pilot.py", *TRIALS, folder / "pilot.tex")
    run("tables.py", "mechanism", folder / "mechanism.tex", "--logs", MODELS)
    run("tables.py", "whatsup", folder / "whatsup.tex", "--logs", *PHOTOS)
    run("tables.py", "captions", folder / "captions.tex", "--logs", MECHANISM, FULL, EXTRA)
    run("tables.py", "direction", folder / "direction.tex", "--logs", MODELS, "--controls", FULL, EXTRA)
    run("tables.py", "full", folder / "full.tex", "--logs", MODELS, "--spice", SPICE)
    run("tables.py", "published", folder / "published.tex", "--logs", MODELS, "--spice", SPICE)


def figures(folder):
    folder.mkdir(parents=True, exist_ok=True)
    run("figure_layout.py", folder / "fig1_layout.png")
    run("figure_mechanism.py", MODELS, folder / "fig2_mechanism.png")
    run("figure_examples.py", ROOT / "data" / "whatsup", PHOTOS[0], folder / "fig3_examples.png")
    run("figure_reward.py", MODELS, FULL, EXTRA, folder / "fig4_reward.png")


if __name__ == "__main__":
    tables(ROOT / "results" / "tables" / "tex")
    figures(ROOT / "figures")
    run("export_csv.py")
    run("results_page.py")
    print("tables, figures, CSV files and docs/results.md are up to date")
