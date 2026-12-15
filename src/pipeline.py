from pathlib import Path
import json
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
OUT_DIR = BASE_DIR / "outputs"

PROC_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    return df


def run_pipeline() -> None:
    orders = clean_columns(pd.read_csv(RAW_DIR / "da_b2b_orders.csv"))
    products = clean_columns(pd.read_csv(RAW_DIR / "da_product_catalogue.csv"))
    customers = clean_columns(pd.read_csv(RAW_DIR / "da_customer_profiles.csv"))

    # Standardize string columns and parse dates
    for df in (orders, products, customers):
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].astype(str).str.strip()

    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")
    orders["order_month"] = orders["order_date"].dt.to_period("M").astype(str)
    orders["order_quarter"] = orders["order_date"].dt.to_period("Q").astype(str)
    orders["return_exceeds_qty_flag"] = orders["return_qty"] > orders["quantity_units"]
    orders["net_quantity_est"] = orders["quantity_units"] - orders["return_qty"]

    customers["first_purchase_date"] = pd.to_datetime(
        customers["first_purchase_date"], errors="coerce"
    )
    customers["last_purchase_date"] = pd.to_datetime(
        customers["last_purchase_date"], errors="coerce"
    )

    # Save cleaned tables
    orders.to_csv(PROC_DIR / "orders_clean.csv", index=False)
    products.to_csv(PROC_DIR / "products_clean.csv", index=False)
    customers.to_csv(PROC_DIR / "customers_clean.csv", index=False)

    # Compute baseline metrics
    total_orders = int(len(orders))
    total_revenue_inr = round(float(orders["total_value_inr"].sum()), 2)
    total_quantity_units = int(orders["quantity_units"].sum())
    avg_order_value_inr = round(float(orders["total_value_inr"].mean()), 2)
    unique_buyers = int(orders["buyer_id"].nunique())
    unique_sellers = int(orders["seller_id"].nunique())
    on_time_rate = round(float(orders["on_time_delivery"].mean() * 100), 2)
    avg_delivery_days = round(float(orders["delivery_days"].mean()), 2)
    return_anomaly_rows = int(orders["return_exceeds_qty_flag"].sum())

    monthly_summary = (
        orders.groupby("order_month", as_index=False)
        .agg(
            orders_count=("order_id", "count"),
            revenue_inr=("total_value_inr", "sum"),
            units_sold=("quantity_units", "sum"),
        )
        .sort_values("order_month")
    )
    monthly_summary.to_csv(OUT_DIR / "baseline_monthly_orders.csv", index=False)

    category_summary = (
        orders.groupby("category", as_index=False)
        .agg(
            orders_count=("order_id", "count"),
            revenue_inr=("total_value_inr", "sum"),
            units_sold=("quantity_units", "sum"),
            return_qty=("return_qty", "sum"),
        )
        .sort_values("revenue_inr", ascending=False)
    )
    category_summary.to_csv(OUT_DIR / "baseline_by_category.csv", index=False)

    city_customer_summary = (
        customers.groupby("city", as_index=False)
        .agg(
            customers_count=("customer_id", "count"),
            profile_total_orders=("total_orders", "sum"),
            profile_total_revenue=("total_revenue", "sum"),
            churned_customers=("churned", "sum"),
        )
        .sort_values("profile_total_revenue", ascending=False)
    )
    city_customer_summary.to_csv(
        OUT_DIR / "baseline_customers_by_city.csv", index=False
    )

    baseline_kpis = {
        "date_range": {
            "min_order_date": str(orders["order_date"].min().date()),
            "max_order_date": str(orders["order_date"].max().date()),
        },
        "orders_kpis": {
            "total_orders": total_orders,
            "total_revenue_inr": total_revenue_inr,
            "total_quantity_units": total_quantity_units,
            "avg_order_value_inr": avg_order_value_inr,
            "unique_buyers": unique_buyers,
            "unique_sellers": unique_sellers,
            "on_time_delivery_pct": on_time_rate,
            "avg_delivery_days": avg_delivery_days,
            "return_exceeds_qty_rows": return_anomaly_rows,
        },
        "catalogue_kpis": {
            "total_products": int(len(products)),
            "categories_count": int(products["category"].nunique()),
            "total_stock_units": int(products["stock_units"].sum()),
        },
        "customer_profile_kpis": {
            "total_customers": int(len(customers)),
            "cities_count": int(customers["city"].nunique()),
            "churned_count": int(customers["churned"].sum()),
            "profile_total_revenue": int(customers["total_revenue"].sum()),
        },
    }

    with open(OUT_DIR / "baseline_kpis.json", "w", encoding="utf-8") as f:
        json.dump(baseline_kpis, f, indent=2)

    print("Pipeline finished successfully.")
    print(json.dumps(baseline_kpis, indent=2))


if __name__ == "__main__":
    run_pipeline()
