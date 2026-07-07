"""UCI 'Diabetes 130-US hospitals' loader (fully open; no credentialing).

Source: https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
Download `diabetic_data.csv` (inside the zip) and pass its path as
``data_path``. ~101,766 encounters, contains `race` and a readmission label.

Preprocessing decisions (standard for this dataset; each is stated in the
thesis methodology):
* Label: readmitted == "<30"  -> 1, else 0 (30-day readmission).
* One encounter per patient (the first, by encounter_id) to avoid the same
  patient appearing in both train and test.
* Drop `weight` (~97% missing), `payer_code` and `medical_specialty`
  (heavily missing), and identifiers.
* Drop encounters that ended in death or hospice (discharge_disposition_id
  in {11,13,14,19,20,21}), which cannot be readmitted by construction.
* Race kept as-is with '?' mapped to 'Other/Unknown'; focal group
  'AfricanAmerican'.
* age is an ordinal bracket in the raw data; mapped to bracket midpoints
  and treated as continuous.
"""
from __future__ import annotations

import pandas as pd

from .base import DatasetBundle, register_dataset

_DEATH_HOSPICE = {11, 13, 14, 19, 20, 21}

_AGE_MID = {
    "[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35,
    "[40-50)": 45, "[50-60)": 55, "[60-70)": 65, "[70-80)": 75,
    "[80-90)": 85, "[90-100)": 95,
}

_CATEGORICAL = [
    "race", "gender", "admission_type_id", "discharge_disposition_id",
    "admission_source_id", "max_glu_serum", "A1Cresult", "metformin",
    "insulin", "change", "diabetesMed",
]
_CONTINUOUS = [
    "age", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses",
]


@register_dataset("uci_diabetes")
def load_uci_diabetes(data_path: str | None = None, **_) -> DatasetBundle:
    if data_path is None:
        raise ValueError(
            "uci_diabetes needs data_path=/path/to/diabetic_data.csv "
            "(download from the UCI repository, dataset id 296)."
        )
    df = pd.read_csv(data_path, na_values="?", low_memory=False)

    df = df.sort_values("encounter_id").drop_duplicates(
        subset="patient_nbr", keep="first"
    )
    df = df[~df["discharge_disposition_id"].isin(_DEATH_HOSPICE)]

    df["readmit_30d"] = (df["readmitted"] == "<30").astype(int)
    df["age"] = df["age"].map(_AGE_MID).astype(float)
    df["race"] = df["race"].fillna("Other/Unknown").replace(
        {"?": "Other/Unknown"}
    )
    df = df[df["gender"].isin(["Male", "Female"])]

    for c in ("max_glu_serum", "A1Cresult"):
        df[c] = df[c].fillna("None")
    for c in ("admission_type_id", "discharge_disposition_id", "admission_source_id"):
        df[c] = df[c].astype(str)

    keep = _CATEGORICAL + _CONTINUOUS + ["readmit_30d"]
    df = df[keep].dropna().reset_index(drop=True)

    return DatasetBundle(
        name="uci_diabetes",
        df=df,
        target="readmit_30d",
        categorical=list(_CATEGORICAL),
        continuous=list(_CONTINUOUS),
        protected={"race": "AfricanAmerican", "gender": "Female"},
        notes="Fully open external-validity dataset; 30-day readmission.",
    )
