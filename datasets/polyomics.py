from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "polyomics"
PROCESSED_DIR = ROOT / "data" / "processed" / "polyomics"

SUBSETS = {
    "all": "all_data",
    "general": "general_polymers_with_sp_abbe_dynamic-dielectric",
    "cellulose": "cellulose",
    "pfas": "PFAS",
    "biodegradable": "biodegradable_candidate_polyester",
    "ladder": "ladder_polymers",
    "small_molecules": "small_molecules",
}

DEFAULT_TARGETS = [
    "density",
    "tg",
    "Rg",
    "fractional_free_volume",
    "static_dielectric_const",
    "refractive_index",
    "refractive_index_sos_589",
    "abbe_number_sos",
]

METADATA_COLUMNS = [
    "UUID",
    "smiles_list",
    "smiles_1",
    "copoly_type",
    "copoly_ratio_list",
    "tacticity",
    "temp",
    "press",
    "check_eq",
    "DP",
    "forcefield",
    "qm_method",
]


def _resolve_source(subset: str, raw_path: Path | str | None = None) -> Path:
    stem = SUBSETS.get(subset, subset)
    candidates = []
    if raw_path is not None:
        p = Path(raw_path)
        if p.is_file():
            return p
        candidates.append(p)
    candidates.append(RAW_DIR)
    for base in candidates:
        for ext in (".parquet", ".csv"):
            f = base / f"{stem}{ext}"
            if f.exists():
                return f
            if stem != subset:
                f2 = base / f"{subset}{ext}"
                if f2.exists():
                    return f2
    raise FileNotFoundError(f"PolyOmics subset '{subset}' not found under {RAW_DIR}")


def _read(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path, columns=columns)
    if columns is not None:
        header = list(pd.read_csv(path, nrows=0).columns)
        usecols = [c for c in columns if c in header]
        return pd.read_csv(path, usecols=usecols, low_memory=False)
    return pd.read_csv(path, low_memory=False)


def load_polyomics(
    subset: str = "all",
    raw_path: Path | str | None = None,
    *,
    targets: list[str] | None = None,
    require_eq: bool = True,
    drop_na_targets: bool = True,
) -> pd.DataFrame:
    path = _resolve_source(subset, raw_path)
    if targets is None:
        targets = DEFAULT_TARGETS
    if raw_path is not None and Path(raw_path).is_file() and Path(raw_path).suffix == ".csv":
        header = list(pd.read_csv(path, nrows=0).columns)
        usecols = [c for c in METADATA_COLUMNS + targets if c in header]
        df = pd.read_csv(path, usecols=usecols, low_memory=False)
    else:
        df = _read(path)
    if "smiles_list" in df.columns:
        smiles = df["smiles_list"]
    elif "smiles_1" in df.columns:
        smiles = df["smiles_1"]
    else:
        raise ValueError(f"Missing smiles_list/smiles_1 in {path}")
    out = pd.DataFrame({"sample_id": df["UUID"].astype(str), "smiles": smiles.astype(str).str.strip()})
    out = out[out["smiles"].ne("") & out["smiles"].ne("nan")]
    for c in METADATA_COLUMNS:
        if c in df.columns and c not in ("UUID", "smiles_list", "smiles_1"):
            out[c] = df[c].values
    present = [t for t in targets if t in df.columns]
    for t in present:
        out[t] = pd.to_numeric(df[t], errors="coerce")
    if require_eq and "check_eq" in out.columns:
        eq = out["check_eq"].fillna(False).astype(bool)
        out = out[eq]
    if drop_na_targets and present:
        out = out.dropna(subset=present, how="all")
    return out.reset_index(drop=True)


def prepare_polyomics(
    subset: str = "all",
    raw_path: Path | str | None = None,
    out_dir: Path = PROCESSED_DIR,
    *,
    targets: list[str] | None = None,
    require_eq: bool = True,
    fmt: str = "parquet",
) -> Path:
    df = load_polyomics(subset, raw_path, targets=targets, require_eq=require_eq)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{subset}.{fmt}"
    if fmt == "parquet":
        df.to_parquet(out, index=False)
    else:
        df.to_csv(out, index=False)
    print(f"PolyOmics[{subset}]: {len(df):,} polymers, {df.shape[1]} columns -> {out}")
    return out


class PolyOmics:
    def __init__(
        self,
        subset: str = "all",
        raw_path: Path | str | None = None,
        *,
        targets: list[str] | None = None,
        require_eq: bool = True,
    ):
        self.subset = subset
        self.df = load_polyomics(subset, raw_path, targets=targets, require_eq=require_eq)
        self.targets = [t for t in (targets or DEFAULT_TARGETS) if t in self.df.columns]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        item = {"sample_id": row["sample_id"], "smiles": row["smiles"]}
        for t in self.targets:
            item[t] = float(row[t])
        return item

    @property
    def smiles(self) -> list[str]:
        return self.df["smiles"].tolist()


class PolyOmicsDataset:
    def __init__(
        self,
        subset: str = "all",
        raw_path: Path | str | None = None,
        *,
        targets: list[str] | None = None,
        require_eq: bool = True,
    ):
        self.data = PolyOmics(subset, raw_path, targets=targets, require_eq=require_eq)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict:
        return self.data[idx]


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare a PolyOmics subset.")
    p.add_argument("--subset", default="all", choices=sorted(SUBSETS))
    p.add_argument("--raw", default=None, help="Path to a PolyOmics csv/parquet or its directory.")
    p.add_argument("--out-dir", default=str(PROCESSED_DIR))
    p.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    p.add_argument("--allow-unconverged", action="store_true")
    p.add_argument("--fmt", choices=["parquet", "csv"], default="parquet")
    args = p.parse_args()

    prepare_polyomics(
        subset=args.subset,
        raw_path=args.raw,
        out_dir=Path(args.out_dir),
        targets=args.targets,
        require_eq=not args.allow_unconverged,
        fmt=args.fmt,
    )


if __name__ == "__main__":
    main()
