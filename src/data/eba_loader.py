"""EBA (European Banking Authority) data loading and synthetic data construction."""

import numpy as np
import pandas as pd


def load_eba_data(filepath: str) -> pd.DataFrame:
    """Load EBA disclosure data from CSV or Excel file.

    Parameters
    ----------
    filepath : str
        Path to EBA disclosure CSV or Excel file.

    Returns
    -------
    pd.DataFrame
        Raw EBA data with columns including institution_name, item_code,
        ref_date, and holdings_meur.
    """
    if filepath.endswith((".xlsx", ".xls")):
        df = pd.read_excel(filepath)
    else:
        df = pd.read_csv(filepath)
    return df


def filter_eba_data(df: pd.DataFrame, item_code: str, ref_date: str) -> pd.DataFrame:
    """Filter EBA data to a specific item code and reference date.

    Parameters
    ----------
    df : pd.DataFrame
        Raw EBA data loaded by load_eba_data.
    item_code : str
        EBA item code identifying the disclosure item (e.g. sovereign holdings).
    ref_date : str
        Reference date string in ISO format (e.g. '2021-12-31').

    Returns
    -------
    pd.DataFrame
        Filtered subset of the input dataframe.
    """
    mask = (df["item_code"] == item_code) & (df["ref_date"] == ref_date)
    return df[mask].copy()


def create_synthetic_eba_six_bank() -> pd.DataFrame:
    """Create synthetic EBA-like data for the six-bank experiment.

    Mimics representative European bank sovereign exposures for six large
    institutions across four sovereign buckets (France, Germany, Italy,
    Netherlands), calibrated so that the two Italian-heavy banks start below
    the stress threshold and trigger contagion.

    Returns
    -------
    pd.DataFrame
        Columns: institution_name, sovereign, holdings_meur.
    """
    banks = [
        "BNP Paribas",
        "Deutsche Bank",
        "UniCredit",
        "Banco Santander",
        "ING Groep",
        "Intesa Sanpaolo",
    ]
    sovereigns = ["France", "Germany", "Italy", "Netherlands"]

    # Holdings in billion EUR — home-bias structure with zero Italy for
    # non-Italian banks.  This ensures that non-Italian banks' exposure
    # to the Italian sovereign channel is zero, so contagion from Italian
    # banks flows only through the small France/Germany/NL channels.
    #
    # Italian banks (UniCredit, Intesa) are calibrated with ≈91–93% Italy
    # so that x_i = x_star - sum_k eta_k * a_{i,k} < 0 under the stress
    # vector eta = (0.35, 0.15, 0.45, 0.05), making them initially distressed.
    #
    # Non-Italian banks hold ZERO Italian sovereign, giving a_{i,Italy}=0
    # and thus receiving zero contagion through the dominant Italian channel.
    # Their residual cross-exposure through France/Germany/NL is small enough
    # that they remain solvent over T=3 with lambda_E=0.075.
    holdings_beur = np.array(
        [
            # France  Germany  Italy  Netherlands
            [490.0, 140.0,   0.0,  70.0],   # BNP Paribas   (70 % FR)
            [ 70.0, 595.0,   0.0,  35.0],   # Deutsche Bank (85 % DE)
            [ 35.0,  14.0, 637.0,  14.0],   # UniCredit     (91 % IT)
            [280.0, 210.0,   0.0, 210.0],   # Banco Santander (mixed)
            [ 70.0, 105.0,   0.0, 525.0],   # ING Groep     (75 % NL)
            [ 21.0,  14.0, 651.0,  14.0],   # Intesa Sanpaolo (93 % IT)
        ]
    )
    # Convert to million EUR (×1000)
    holdings_meur = holdings_beur * 1000.0

    rows = []
    for i, bank in enumerate(banks):
        for k, sov in enumerate(sovereigns):
            rows.append(
                {
                    "institution_name": bank,
                    "sovereign": sov,
                    "holdings_meur": holdings_meur[i, k],
                }
            )
    return pd.DataFrame(rows)


def create_synthetic_eba_116_bank() -> pd.DataFrame:
    """Create synthetic EBA-like data for the 116-bank experiment.

    Generates 116 banks with sovereign exposures across K=38 sovereign buckets,
    using a home-bias structure similar to European banking reality.  Total
    sovereign AUM is scaled to approximately EUR 3.9143tn.

    Returns
    -------
    pd.DataFrame
        Columns: institution_name, sovereign, holdings_meur.
    """
    rng = np.random.default_rng(42)

    # 38 sovereign buckets: EU-27 + 11 additional European/EEA countries.
    sovereigns = [
        "France", "Germany", "Italy", "Netherlands", "Spain", "Belgium",
        "Austria", "Sweden", "Denmark", "Finland", "Ireland", "Portugal",
        "Greece", "Luxembourg", "Czech Republic", "Poland", "Hungary",
        "Romania", "Slovakia", "Croatia", "Slovenia", "Bulgaria", "Estonia",
        "Latvia", "Lithuania", "Cyprus", "Malta",
        "United Kingdom", "Switzerland", "Norway", "Iceland",
        "Liechtenstein", "Turkey", "United States", "Japan",
        "China", "Other Developed", "Other Emerging",
    ]
    K = len(sovereigns)  # 38

    # Country-level GDP weights (approximate, relative) for off-diagonal spread.
    gdp_weights = np.array([
        2800, 3800, 2100, 900, 1400, 500, 400, 550, 350, 270, 380, 230,
        200, 70, 250, 590, 170, 230, 100, 58, 55, 70, 30, 34, 55, 22, 14,
        2800, 750, 480, 24, 6, 800, 21000, 5000, 15000, 2000, 3000,
    ], dtype=float)
    gdp_weights /= gdp_weights.sum()

    # Number of banks per country (home country index), aligned with sovereigns.
    # Larger banking sectors (FR, DE, IT, ES, UK) receive more banks.
    # Total must equal N=116.
    country_bank_counts = np.array([
        7, 7, 6, 4, 6,   # France, Germany, Italy, Netherlands, Spain
        4, 4, 4, 4, 3,   # Belgium, Austria, Sweden, Denmark, Finland
        4, 4, 4, 3, 3,   # Ireland, Portugal, Greece, Luxembourg, Czech Republic
        4, 2, 2, 2, 2,   # Poland, Hungary, Romania, Slovakia, Croatia
        2, 2, 1, 1, 1,   # Slovenia, Bulgaria, Estonia, Latvia, Lithuania
        1, 1, 6, 4, 3,   # Cyprus, Malta, United Kingdom, Switzerland, Norway
        1, 1, 2, 3, 2,   # Iceland, Liechtenstein, Turkey, United States, Japan
        2, 2, 2,          # China, Other Developed, Other Emerging
    ], dtype=int)
    assert country_bank_counts.sum() == 116, country_bank_counts.sum()

    # Average sovereign AUM per bank (million EUR) ~ 3,914,300 / 116 ≈ 33,744.
    target_total_meur = 3_914_300.0
    avg_aum = target_total_meur / 116.0

    # Home-bias concentration parameter for Dirichlet draw.
    home_bias_strength = 12.0

    rows = []
    bank_idx = 0
    for c_idx, n_banks in enumerate(country_bank_counts):
        for b in range(n_banks):
            # Dirichlet concentration: heavily loaded on home country.
            alpha = gdp_weights.copy() * 0.5
            alpha[c_idx] += home_bias_strength

            # Draw portfolio weights.
            weights = rng.dirichlet(alpha)

            # Draw total AUM (log-normal around average, σ=0.5 in log-space).
            aum = avg_aum * np.exp(rng.normal(0.0, 0.4))

            holdings = weights * aum

            # Institution name.
            name = f"Bank_{bank_idx:03d}_C{c_idx}"
            for k, sov in enumerate(sovereigns):
                rows.append(
                    {
                        "institution_name": name,
                        "sovereign": sov,
                        "holdings_meur": holdings[k],
                    }
                )
            bank_idx += 1

    df = pd.DataFrame(rows)
    # Rescale so total exactly matches target.
    total = df["holdings_meur"].sum()
    df["holdings_meur"] *= target_total_meur / total
    return df
