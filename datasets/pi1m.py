from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "pi1m"
PROCESSED_DIR = ROOT / "data" / "processed" / "pi1m"

URLS = {
    "PI1M.csv": "https://raw.githubusercontent.com/RUIMINMA1996/PI1M/master/PI1M.csv",
    "PI1M_v2.csv": "https://raw.githubusercontent.com/RUIMINMA1996/PI1M/master/PI1M_v2.csv",
}


def download(filename: str = "PI1M_v2.csv", dest_dir: Path = RAW_DIR, force: bool = False) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    if dest.exists() and not force:
        return dest
    urllib.request.urlretrieve(URLS[filename], dest)
    return dest


def _find_raw_file(raw_path: Path | None = None) -> Path:
    if raw_path is not None:
        raw_path = Path(raw_path)
        if raw_path.is_dir():
            for name in ("PI1M_v2.csv", "PI1M.csv"):
                if (raw_path / name).exists():
                    return raw_path / name
            raise FileNotFoundError(f"No PI1M csv found in {raw_path}")
        if raw_path.is_file():
            return raw_path
        raise FileNotFoundError(raw_path)
    for name in ("PI1M_v2.csv", "PI1M.csv"):
        if (RAW_DIR / name).exists():
            return RAW_DIR / name
    return download("PI1M_v2.csv")


def load_pi1m(
    raw_path: Path | str | None = None,
    *,
    validate: bool = False,
    limit: int | None = None,
) -> pd.DataFrame:
    path = _find_raw_file(Path(raw_path) if raw_path is not None else None)
    df = pd.read_csv(path, nrows=limit)
    rename = {c: c.strip().lower().replace(" ", "_") for c in df.columns}
    df = df.rename(columns=rename)
    if "smiles" not in df.columns:
        raise ValueError(f"Missing SMILES column in {path}: {list(df.columns)}")
    if "sa_score" not in df.columns:
        df["sa_score"] = float("nan")
    df["smiles"] = df["smiles"].astype(str).str.strip()
    df = df[df["smiles"].ne("") & df["smiles"].ne("nan")].drop_duplicates("smiles")
    if validate:
        from rdkit import Chem

        mask = df["smiles"].map(lambda s: Chem.MolFromSmiles(s) is not None)
        df = df[mask]
    return df[["smiles", "sa_score"]].reset_index(drop=True)


def prepare_pi1m(
    raw_path: Path | str | None = None,
    out_dir: Path = PROCESSED_DIR,
    *,
    validate: bool = False,
    limit: int | None = None,
    fmt: str = "parquet",
) -> Path:
    df = load_pi1m(raw_path, validate=validate, limit=limit)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"pi1m.{fmt}"
    if fmt == "parquet":
        df.to_parquet(out, index=False)
    else:
        df.to_csv(out, index=False)
    print(f"PI1M: {len(df):,} polymers -> {out}")
    return out


class PI1M:
    def __init__(self, raw_path: Path | str | None = None, *, validate: bool = False):
        self.df = load_pi1m(raw_path, validate=validate)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        return {"smiles": row["smiles"], "sa_score": float(row["sa_score"])}

    @property
    def smiles(self) -> list[str]:
        return self.df["smiles"].tolist()


class PI1MDataset:
    def __init__(self, data: PI1M | pd.DataFrame | None = None, *, validate: bool = False):
        if data is None:
            data = PI1M(validate=validate)
        self.data = data if hasattr(data, "__getitem__") and not isinstance(data, pd.DataFrame) else PI1M.__new__(PI1M)
        if isinstance(data, pd.DataFrame):
            self.data.df = data.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict:
        return self.data[idx]


def main() -> None:
    p = argparse.ArgumentParser(description="Download and prepare the PI1M dataset.")
    p.add_argument("--raw", default=None, help="Path to PI1M csv (or directory).")
    p.add_argument("--out-dir", default=str(PROCESSED_DIR))
    p.add_argument("--download", action="store_true", help="Download PI1M_v2.csv if missing.")
    p.add_argument("--validate", action="store_true", help="Filter invalid SMILES with RDKit.")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--fmt", choices=["parquet", "csv"], default="parquet")
    args = p.parse_args()

    if args.download:
        path = download("PI1M_v2.csv")
        print(f"Downloaded: {path}")
    prepare_pi1m(args.raw, Path(args.out_dir), validate=args.validate, limit=args.limit, fmt=args.fmt)


if __name__ == "__main__":
    main()
