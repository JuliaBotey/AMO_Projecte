import os
import pandas as pd
import numpy as np


def load_and_clean_data(
    orders_path: str = os.path.join("data", "DataCoSupplyChainDataset.csv"),
    exclude_canceled: bool = True,
) -> pd.DataFrame:
    """
    Carrega i neteja el CSV de comandes de DataCo des de la carpeta /data.
    Accepta tant els noms de columna originals de Kaggle ("Category Name",
    "Days for shipping (real)", ...) com els normalitzats ("Category_Name", ...).
    """
    # DataCoSupplyChainDataset.csv acostuma a tenir codificació latin-1 / ISO-8859-1 o utf-8
    try:
        df = pd.read_csv(orders_path, encoding="utf-8", sep=None, engine="python")
    except UnicodeDecodeError:
        df = pd.read_csv(orders_path, encoding="latin-1", sep=None, engine="python")

    # Normalització de noms de columnes: "Category Name" -> "Category_Name",
    # "Days for shipping (real)" -> "Days_for_shipping_real"
    df.columns = [
        c.strip().rstrip(";").replace(" (", "_").replace(")", "").replace(" ", "_")
        for c in df.columns
    ]

    # Filtrar comandes cancel·lades o sospitoses de frau
    if exclude_canceled and "Order_Status" in df.columns:
        valid_statuses = {
            "COMPLETE",
            "CLOSED",
            "PROCESSING",
            "PENDING",
            "PENDING_PAYMENT",
            "ON_HOLD",
            "PAYMENT_REVIEW",
        }
        df = df[df["Order_Status"].isin(valid_statuses)].copy()

    # Eliminar files sense informació essencial
    required_cols = [
        "Category_Name",
        "Order_Region",
        "Shipping_Mode",
        "Order_Item_Quantity",
        "Order_Profit_Per_Order",
        "Late_delivery_risk",
    ]
    df = df.dropna(subset=required_cols).copy()
    # Espais sobrants en els textos (p. ex. "West of USA " -> "West of USA")
    for col in ["Category_Name", "Order_Region", "Shipping_Mode"]:
        df[col] = df[col].astype(str).str.strip().str.rstrip(";")
    df = df[df["Order_Item_Quantity"] > 0].copy()

    # Benefici unitari per línia de comanda (s'utilitza a l'anàlisi de robustesa)
    df["unit_profit"] = df["Order_Profit_Per_Order"] / df["Order_Item_Quantity"]

    return df


def build_model_parameters(
    df: pd.DataFrame,
    top_categories: int | None = 8,
    top_regions: int | None = 8,
    capacity_multiplier: float = 1.05,
) -> dict:
    """
    Construeix les matrius i diccionaris de paràmetres del model matemàtic:
      - I: llista de categories (Category_Name)
      - R: llista de regions (Order_Region)
      - M: llista de modes d'enviament (Shipping_Mode)
      - b: array (|I|, |R|, |M|) amb benefici unitari mitjà b_{i,r,m}
      - p: array (|I|, |R|, |M|) amb risc de retard p_{i,r,m} en [0.01, 1.0]
      - D: array (|I|, |R|) amb demanda observada D_{i,r}
      - C: array (|R|, |M|) amb capacitat operativa C_{r,m}
      - x_hist: array (|I|, |R|, |M|) amb volum històric real enviat
      - lambda_0: valor base calibrat per a lambda (per a alpha = 2)
    """
    df_sub = df.copy()

    if top_categories is not None:
        selected_cats = (
            df_sub.groupby("Category_Name")["Order_Item_Quantity"]
            .sum()
            .nlargest(top_categories)
            .index.tolist()
        )
        df_sub = df_sub[df_sub["Category_Name"].isin(selected_cats)]

    if top_regions is not None:
        selected_regs = (
            df_sub.groupby("Order_Region")["Order_Item_Quantity"]
            .sum()
            .nlargest(top_regions)
            .index.tolist()
        )
        df_sub = df_sub[df_sub["Order_Region"].isin(selected_regs)]

    categories = sorted(df_sub["Category_Name"].unique().tolist())
    regions = sorted(df_sub["Order_Region"].unique().tolist())
    preferred_modes = ["Standard Class", "Second Class", "First Class", "Same Day"]
    present_modes = df_sub["Shipping_Mode"].unique().tolist()
    modes = [m for m in preferred_modes if m in present_modes] + [
        m for m in sorted(present_modes) if m not in preferred_modes
    ]

    cat_idx = {c: idx for idx, c in enumerate(categories)}
    reg_idx = {r: idx for idx, r in enumerate(regions)}
    mod_idx = {m: idx for idx, m in enumerate(modes)}

    n_i, n_r, n_m = len(categories), len(regions), len(modes)

    b = np.zeros((n_i, n_r, n_m), dtype=float)
    p = np.zeros((n_i, n_r, n_m), dtype=float)
    x_hist = np.zeros((n_i, n_r, n_m), dtype=float)

    # Agregació per (Category_Name, Order_Region, Shipping_Mode)
    grouped = (
        df_sub.groupby(["Category_Name", "Order_Region", "Shipping_Mode"])
        .agg(
            total_qty=("Order_Item_Quantity", "sum"),
            total_profit=("Order_Profit_Per_Order", "sum"),
            mean_late_risk=("Late_delivery_risk", "mean"),
        )
        .reset_index()
    )

    # Risc mitjà per mode: valor de reserva si alguna combinació (i,r,m) no té dades
    mode_risk_fallback = (
        df_sub.groupby("Shipping_Mode")["Late_delivery_risk"].mean().to_dict()
    )

    observed_mask = np.zeros((n_i, n_r, n_m), dtype=bool)
    for _, row in grouped.iterrows():
        i = cat_idx[row["Category_Name"]]
        r = reg_idx[row["Order_Region"]]
        m = mod_idx[row["Shipping_Mode"]]

        qty = float(row["total_qty"])  # sempre > 0 (s'han filtrat quantitats <= 0)
        # b = benefici total / unitats (es manté el valor real encara que sigui negatiu)
        b[i, r, m] = float(row["total_profit"]) / qty
        # Evitem p = 0 exacte per garantir estricta convexitat de la penalització
        p[i, r, m] = float(np.clip(row["mean_late_risk"], 0.01, 1.0))
        x_hist[i, r, m] = qty
        observed_mask[i, r, m] = True

    # Omplir combinacions sense dades històriques amb valors conservadors
    for i in range(n_i):
        for r in range(n_r):
            for m_name, m in mod_idx.items():
                if not observed_mask[i, r, m]:
                    b[i, r, m] = 0.0
                    p[i, r, m] = float(
                        np.clip(mode_risk_fallback.get(m_name, 0.5), 0.01, 1.0)
                    )

    # Demanda D_{i,r} = suma històrica de quantitats per categoria i regió
    D = x_hist.sum(axis=2)

    # Capacitat C_{r,m} = volum històric observat a (regió, mode) * factor de marge
    C = x_hist.sum(axis=0) * capacity_multiplier

    # Calibració d'escala lambda_0 per a alpha = 2: el cost marginal de penalització
    # en el volum mitjà, 2 * lambda * p_mitjà * x_mitjà, iguala el benefici mitjà b_mitjà
    b_bar = float(np.mean(b[b > 0]))
    p_bar = float(np.mean(p[observed_mask]))
    x_bar = float(np.mean(x_hist[observed_mask]))
    lambda_0 = b_bar / (2.0 * p_bar * x_bar)

    return {
        "categories": categories,
        "regions": regions,
        "modes": modes,
        "b": b,
        "p": p,
        "D": D,
        "C": C,
        "x_hist": x_hist,
        "lambda_0": lambda_0,
        "n_unobserved": int((~observed_mask).sum()),
    }


if __name__ == "__main__":
    df_orders = load_and_clean_data()
    params = build_model_parameters(df_orders, top_categories=8, top_regions=8)
    print(f"Files netes: {len(df_orders)}")
    print(
        f"Dimensions del model: |I|={len(params['categories'])}, "
        f"|R|={len(params['regions'])}, |M|={len(params['modes'])}"
    )
    print(f"Combinacions sense dades: {params['n_unobserved']}")
    print(f"Lambda_0 calibrat (alpha=2): {params['lambda_0']:.6e}")
