"""MIMIC-IV cohort construction (in-hospital mortality).

Works identically for:
* MIMIC-IV v3.1 (PhysioNet, credentialed) — pass the root that contains
  `hosp/` and `icu/`.
* MIMIC-IV Clinical Database Demo v2.2 (fully open, 100 patients) — same
  layout, so the same code runs end-to-end without credentialing.

Cohort definition (kept deliberately simple and auditable; the thesis
methodology chapter defends each choice):
* Unit of analysis: one ICU stay per patient (the first ICU stay of the
  first hospital admission), adults only (anchor_age >= 18).
* Label: hospital_expire_flag of the enclosing admission (in-hospital
  mortality).
* Features available at/near ICU admission: demographics (age, gender,
  coarse race, insurance, marital status, language), admission type and
  location, and first-24h summaries of a small set of routinely charted
  vitals plus ICD diagnosis count for the admission.
* Vitals are read from icu/chartevents.csv(.gz) restricted to a fixed
  itemid whitelist (MetaVision itemids: HR 220045, SBP 220179, RR 220210,
  SpO2 220277, Temp C 223762) and to the first 24h of the ICU stay.
  chartevents is large (~330M rows in full MIMIC-IV); the reader streams
  it in chunks. Set ``include_vitals=False`` to build a demographics-only
  cohort quickly.

Nothing here queries the network; PhysioNet download instructions are in
the README (credentialing + `wget -r -N -c -np --user ... ` per PhysioNet).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .base import DatasetBundle, coarsen_race, register_dataset

_VITAL_ITEMIDS = {
    220045: "hr",
    220179: "sbp",
    220210: "rr",
    220277: "spo2",
    223762: "temp_c",
}

_CATEGORICAL = [
    "gender", "race", "insurance", "marital_status", "language",
    "admission_type", "first_careunit",
]
_BASE_CONTINUOUS = ["age", "n_diagnoses"]


def _read(root: Path, rel: str, **kw) -> pd.DataFrame:
    for suffix in (".csv.gz", ".csv"):
        p = root / (rel + suffix)
        if p.exists():
            return pd.read_csv(p, **kw)
    raise FileNotFoundError(f"Neither {rel}.csv.gz nor {rel}.csv under {root}")


def _first24h_vitals(root: Path, stays: pd.DataFrame) -> pd.DataFrame:
    """Stream chartevents in chunks; mean/min/max of whitelisted vitals in
    the first 24h of each selected ICU stay."""
    intime = stays.set_index("stay_id")["intime"]
    usecols = ["stay_id", "charttime", "itemid", "valuenum"]
    frames = []
    reader = None
    for suffix in (".csv.gz", ".csv"):
        p = root / ("icu/chartevents" + suffix)
        if p.exists():
            reader = pd.read_csv(p, usecols=usecols, chunksize=5_000_000)
            break
    if reader is None:
        raise FileNotFoundError("icu/chartevents not found")
    for chunk in reader:
        chunk = chunk[
            chunk["itemid"].isin(_VITAL_ITEMIDS)
            & chunk["stay_id"].isin(intime.index)
            & chunk["valuenum"].notna()
        ]
        if chunk.empty:
            continue
        chunk["charttime"] = pd.to_datetime(chunk["charttime"])
        t0 = chunk["stay_id"].map(intime)
        within = (chunk["charttime"] >= t0) & (
            chunk["charttime"] <= t0 + pd.Timedelta(hours=24)
        )
        frames.append(chunk[within])
    if not frames:
        return pd.DataFrame({"stay_id": []})
    ev = pd.concat(frames, ignore_index=True)
    ev["vital"] = ev["itemid"].map(_VITAL_ITEMIDS)
    agg = ev.pivot_table(
        index="stay_id", columns="vital", values="valuenum",
        aggfunc=["mean", "min", "max"],
    )
    agg.columns = [f"{v}_{stat}" for stat, v in agg.columns]
    return agg.reset_index()


def _build(root: str | Path, include_vitals: bool = True) -> DatasetBundle:
    root = Path(root)
    patients = _read(root, "hosp/patients")
    admissions = _read(
        root, "hosp/admissions", parse_dates=["admittime", "dischtime"]
    )
    icustays = _read(root, "icu/icustays", parse_dates=["intime", "outtime"])
    diagnoses = _read(root, "hosp/diagnoses_icd", usecols=["hadm_id"])

    first_adm = admissions.sort_values("admittime").drop_duplicates(
        "subject_id", keep="first"
    )
    stays = icustays.merge(
        first_adm[
            [
                "subject_id", "hadm_id", "admittime", "admission_type",
                "insurance", "language", "marital_status", "race",
                "hospital_expire_flag",
            ]
        ],
        on=["subject_id", "hadm_id"],
        how="inner",
    )
    stays = stays.sort_values("intime").drop_duplicates("subject_id", keep="first")

    stays = stays.merge(
        patients[["subject_id", "gender", "anchor_age"]], on="subject_id"
    )
    stays = stays[stays["anchor_age"] >= 18].copy()
    stays["age"] = stays["anchor_age"].astype(float)
    stays["race"] = coarsen_race(stays["race"])
    stays["marital_status"] = stays["marital_status"].fillna("UNKNOWN")
    stays["language"] = np.where(
        stays["language"].astype(str).str.upper().eq("ENGLISH"),
        "English", "Other",
    )
    ndx = diagnoses.groupby("hadm_id").size().rename("n_diagnoses")
    stays = stays.merge(ndx, on="hadm_id", how="left")
    stays["n_diagnoses"] = stays["n_diagnoses"].fillna(0).astype(float)

    continuous = list(_BASE_CONTINUOUS)
    if include_vitals:
        vit = _first24h_vitals(root, stays[["stay_id", "intime"]])
        stays = stays.merge(vit, on="stay_id", how="left")
        vcols = [c for c in stays.columns if c.split("_")[0] in
                 {"hr", "sbp", "rr", "spo2", "temp"}]
        for c in vcols:
            stays[c] = stays[c].fillna(stays[c].median())
        continuous += sorted(vcols)

    stays["mortality"] = stays["hospital_expire_flag"].astype(int)
    keep = _CATEGORICAL + continuous + ["mortality"]
    df = stays[keep].dropna().reset_index(drop=True)

    return DatasetBundle(
        name="mimic_iv",
        df=df,
        target="mortality",
        categorical=list(_CATEGORICAL),
        continuous=continuous,
        protected={"race": "Black", "gender": "F", "insurance": "Medicaid"},
        notes="First ICU stay per adult patient; in-hospital mortality.",
    )


@register_dataset("mimic_iv")
def load_mimic_iv(data_path: str | None = None, include_vitals: bool = True, **_):
    if data_path is None:
        raise ValueError("mimic_iv needs data_path=<root containing hosp/ and icu/>")
    return _build(data_path, include_vitals=include_vitals)


@register_dataset("mimic_demo")
def load_mimic_demo(data_path: str | None = None, include_vitals: bool = True, **_):
    if data_path is None:
        raise ValueError("mimic_demo needs data_path=<demo root>")
    b = _build(data_path, include_vitals=include_vitals)
    b.name = "mimic_demo"
    b.notes += " (open 100-patient demo; plumbing check, not powered for inference)"
    return b
