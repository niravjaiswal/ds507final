"""Check the headline labels by hand, one headline at a time.

`label_draft` holds the first-pass drafts, `label` the final labels, and
`reviewed_by` who confirmed each one. Blind by default: the existing labels
are hidden while you choose, so they cannot anchor your judgement. Your choice
goes into `label` and the row is marked `reviewed_by=author`. Progress is saved after every answer: quit at any
time and rerun to pick up where you left off.

Labeling rule: the likely effect on the stock or market named in the headline,
from an investor's point of view (not the general emotional tone).
  positive  price up, upgrades, buy calls, strong demand or results, risk easing
  negative  price down, selloffs, sell calls, bubble or regulatory warnings, CEO turmoil
  neutral   no clear direction: questions, explainers, "worth watching" lists, mixed news

Usage:
  python scripts/review_labels.py               # rows you have not checked yet
  python scripts/review_labels.py --all         # every row, including ones you checked
  python scripts/review_labels.py --show-draft  # show the first-pass draft while choosing
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "data" / "headlines_labeled.csv"
KEYS = {"p": "positive", "n": "negative", "u": "neutral"}
TRUE_STRINGS = {"true", "1", "yes", "y"}


def as_bool(col: pd.Series) -> pd.Series:
    """Read True/False written by pandas, Excel (TRUE/FALSE) or by hand (yes/no, 1/0)."""
    return col.astype(str).str.strip().str.lower().isin(TRUE_STRINGS)


def kappa_text(a: pd.Series, b: pd.Series) -> str:
    """Cohen's kappa, or a note when it is undefined (only one label value used so far)."""
    if pd.concat([a, b]).nunique() < 2:
        return "kappa not defined yet: only one label value so far"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f"Cohen's kappa {cohen_kappa_score(a, b):.2f}"


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    if "label_draft" not in df.columns:  # keep the original label before anything changes
        df.insert(df.columns.get_loc("label"), "label_draft", df["label"])
    if "reviewed_by" not in df.columns:
        df["reviewed_by"] = ""
    df["label_reviewed"] = as_bool(df["label_reviewed"])
    df["reviewed_by"] = df["reviewed_by"].astype(str).str.strip().str.lower()
    return df


def summary(df: pd.DataFrame) -> None:
    mine = df[df["reviewed_by"] == "author"]
    print(f"\n{len(mine)} of {len(df)} headlines checked by you; "
          f"{int((df['reviewed_by'] != 'author').sum())} not yet confirmed by you.")
    if len(mine) == 0:
        return
    agree = (mine["label"] == mine["label_draft"]).mean()
    print(f"Your labels vs. the first-pass drafts: {agree:.1%} agree ({kappa_text(mine['label_draft'], mine['label'])}).")
    changed = mine[mine["label"] != mine["label_draft"]]
    if len(changed):
        print(f"Different from the first pass ({len(changed)}):")
        for _, r in changed.iterrows():
            print(f"  id {r['id']:>3}: {r['label_draft']} -> {r['label']}  {r['headline']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="review every row, not just ones you have not checked")
    ap.add_argument("--show-draft", action="store_true", help="show the first-pass draft while choosing")
    ap.add_argument("--file", type=Path, default=DEFAULT_CSV, help="CSV to review (default: %(default)s)")
    args = ap.parse_args()

    df = load(args.file)
    todo = df.index if args.all else df.index[df["reviewed_by"] != "author"]
    if len(todo) == 0:
        print("You have checked every headline.")
        summary(df)
        return

    print(__doc__.split("Usage:")[0].strip().split("\n\n", 2)[-1])
    print(f"\n{len(todo)} headlines to check. Keys: p = positive, n = negative, u = neutral, "
          "s = skip, q = save and quit.")
    for i, idx in enumerate(todo, start=1):
        row = df.loc[idx]
        print(f"\n[{i}/{len(todo)}] id {row['id']} | {row['published']} | {row['source']}")
        print(f"  {row['headline']}")
        if args.show_draft:
            print(f"  first-pass draft: {row['label_draft']}")
        while True:
            try:
                ans = input("  label [p/n/u, s, q] > ").strip().lower()
            except EOFError:
                ans = "q"
            if ans in KEYS:
                df.at[idx, "label"] = KEYS[ans]
                df.at[idx, "label_reviewed"] = True
                df.at[idx, "reviewed_by"] = "author"
                df.to_csv(args.file, index=False)
                break
            if ans == "s":
                break
            if ans == "q":
                summary(df)
                return
            print("  type p, n, u, s or q")
    summary(df)


if __name__ == "__main__":
    main()
