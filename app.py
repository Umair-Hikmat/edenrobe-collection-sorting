import io
import re
import zipfile
from collections import Counter
from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Collection Sorting Engine", page_icon="🛍️", layout="wide")
st.title("E-commerce Collection Sorting Engine")
st.caption("Upload a raw collection export, generate a default bulk sort, or configure and export selected collections.")

DEFAULT_WEIGHTS = {
    "Last 30 days sales": 30,
    "Size availability": 20,
    "Campaign priority": 20,
    "Inventory depth": 15,
    "New arrival": 15,
}

ALIASES = {
    "collection": ["Collection", "Collection Name"],
    "product": ["Product", "Product Title", "Title"],
    "product_id": ["Product ID", "Product Id", "ID"],
    "product_type": ["Product type", "Product Type", "Type"],
    "campaign": ["Campaign metafield", "Campaign", "Campaign Name"],
    "in_stock": ["In-stock size count", "In Stock Size Count", "In-stock sizes count"],
    "total_sizes": ["Total sizes", "Total Sizes"],
    "sales": ["Last 30 days net sale qty", "Last 30 Days Net Sale Qty", "Net Sales Qty"],
    "inventory": ["Available qty", "Available Quantity", "Available Qty"],
    "publish_utc": ["Publish date (UTC)", "Published At", "Publish Date"],
    "price_variants": ["Variant prices (USD)", "Variant Prices (USD)"],
    "price": ["Price", "Price USD", "Variant Price"],
}

def find_col(df, key, required=False):
    for c in ALIASES[key]:
        if c in df.columns:
            return c
    if required:
        raise ValueError(f"Missing required column for {key}. Expected one of: {', '.join(ALIASES[key])}")
    return None

def to_num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce").fillna(0)

def extract_price(value):
    if pd.isna(value):
        return np.nan
    vals = re.findall(r"=\s*([0-9]+(?:\.[0-9]+)?)", str(value))
    if vals:
        return min(map(float, vals))
    vals = re.findall(r"(?<![A-Za-z])(?:USD\s*)?\$?\s*([0-9]+(?:\.[0-9]+)?)", str(value))
    return float(vals[0]) if vals else np.nan

def price_band(x, bands):
    if pd.isna(x):
        return "Unknown"
    for label, upper in bands:
        if x < upper:
            return label
    return bands[-1][0]

def prepare_data(raw, currency, new_days, bands):
    c_collection = find_col(raw, "collection", True)
    c_product = find_col(raw, "product", True)
    c_type = find_col(raw, "product_type")
    c_campaign = find_col(raw, "campaign")
    c_in = find_col(raw, "in_stock")
    c_total = find_col(raw, "total_sizes")
    c_sales = find_col(raw, "sales")
    c_inv = find_col(raw, "inventory")
    c_pub = find_col(raw, "publish_utc")
    c_price_var = find_col(raw, "price_variants")
    c_price = find_col(raw, "price")

    if c_in is None or c_total is None:
        raise ValueError("Required size availability fields are missing: In-stock size count and Total sizes.")
    if c_sales is None or c_inv is None:
        raise ValueError("Required sales/inventory fields are missing: Last 30 days net sale qty and Available qty.")

    d = raw.copy()
    d["_source_order"] = np.arange(len(d))
    d["_sales"] = to_num(d[c_sales])
    d["_inventory"] = to_num(d[c_inv])
    d["_in_stock"] = to_num(d[c_in])
    d["_total_sizes"] = to_num(d[c_total])
    d["Availability %"] = np.where(d["_total_sizes"] > 0, d["_in_stock"] / d["_total_sizes"] * 100, 0).clip(0, 100)

    def tier(v):
        if v <= 0: return "4 - Out of Stock"
        if v < 50: return "3 - Low (1–49%)"
        if v < 70: return "2 - Secondary (50–69%)"
        return "1 - Primary (70–100%)"
    d["Availability Tier"] = d["Availability %"].map(tier)

    if c_type:
        d["Product Type (Sort)"] = d[c_type].fillna("").astype(str).str.strip().replace("", "Unclassified")
    else:
        d["Product Type (Sort)"] = "Unclassified"

    if c_campaign:
        d["Campaign Assigned"] = d[c_campaign].fillna("").astype(str).str.strip().ne("").map({True:"Yes", False:"No"})
        d["Campaign Priority Score"] = d["Campaign Assigned"].map({"Yes":100.0, "No":0.0})
    else:
        d["Campaign Assigned"] = "No"
        d["Campaign Priority Score"] = 0.0

    if c_pub:
        p = pd.to_datetime(d[c_pub], errors="coerce", utc=True)
        today_utc = pd.Timestamp.now(tz="UTC").normalize()
        d["New arrival (N days)"] = ((p >= today_utc - pd.Timedelta(days=new_days-1)) & (p <= today_utc + pd.Timedelta(days=1))).astype(int)
    else:
        d["New arrival (N days)"] = 0

    if c_price_var:
        d["Price (Sort)"] = d[c_price_var].apply(extract_price)
    elif c_price:
        d["Price (Sort)"] = pd.to_numeric(d[c_price], errors="coerce")
    else:
        d["Price (Sort)"] = np.nan

    d["Price Band"] = d["Price (Sort)"].apply(lambda x: price_band(x, bands))
    return d, c_collection, c_product, c_type, c_campaign

def greedy_balanced_sort(g, weights, max_type, max_band):
    sales = g["_sales"]
    max_sales = sales.max()
    sales_score = sales / max_sales * 100 if max_sales > 0 else pd.Series(0.0, index=g.index)
    availability_score = g["Availability %"].clip(0, 100)
    inventory_score = (g["_inventory"].clip(lower=0) / 30 * 100).clip(upper=100)
    campaign_score = g["Campaign Priority Score"]
    new_score = g["New arrival (N days)"] * 100
    total_w = sum(weights.values()) or 1
    g = g.copy()
    g["Merchandising Score"] = (
        weights["Last 30 days sales"] * sales_score +
        weights["Size availability"] * availability_score +
        weights["Campaign priority"] * campaign_score +
        weights["Inventory depth"] * inventory_score +
        weights["New arrival"] * new_score
    ) / total_w
    g["Merchandising Score"] = g["Merchandising Score"].round(2)

    tier_order = ["1 - Primary (70–100%)", "2 - Secondary (50–69%)", "3 - Low (1–49%)", "4 - Out of Stock"]
    out = []
    for tier in tier_order:
        pool = g[g["Availability Tier"] == tier].copy()
        if pool.empty:
            continue
        pool = pool.sort_values(
            ["Merchandising Score", "_sales", "_inventory", "_source_order"],
            ascending=[False, False, False, True], kind="mergesort"
        )
        remaining = pool.index.tolist()
        chosen = []
        type_hist, band_hist = [], []
        while remaining:
            eligible = []
            for idx in remaining:
                ptype = pool.at[idx, "Product Type (Sort)"]
                band = pool.at[idx, "Price Band"]
                type_ok = max_type <= 0 or len(type_hist) < max_type or not all(x == ptype for x in type_hist[-max_type:])
                band_ok = max_band <= 0 or len(band_hist) < max_band or not all(x == band for x in band_hist[-max_band:])
                if type_ok and band_ok:
                    eligible.append(idx)
            # If constraints cannot be met, relax only the constraint blocking all remaining products.
            if not eligible:
                eligible = remaining[:]
            best = eligible[0]
            chosen.append(best)
            type_hist.append(pool.at[best, "Product Type (Sort)"])
            band_hist.append(pool.at[best, "Price Band"])
            remaining.remove(best)
        out.append(pool.loc[chosen])
    result = pd.concat(out) if out else g.iloc[0:0].copy()
    result["Sort Position"] = range(1, len(result) + 1)
    result["Sorting Rationale"] = "Availability tier first; score-led ranking with consecutive Product Type and Price Band controls. Constraints relax only when no eligible alternative remains."
    return result

def export_csv(df):
    return df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")

def sort_collections(prepared, selected, weights, max_type, max_band):
    parts = []
    for collection in selected:
        g = prepared[prepared["_collection_name"] == collection].copy()
        if not g.empty:
            parts.append(greedy_balanced_sort(g, weights, max_type, max_band))
    if not parts:
        return prepared.iloc[0:0].copy()
    return pd.concat(parts, ignore_index=True)

uploaded = st.file_uploader("Upload raw collection CSV", type=["csv"])
if uploaded is None:
    st.info("Upload your raw Shopify collection export to begin. The app detects Product Type, Campaign, sales, inventory, size availability, publish date and price fields.")
    st.stop()

try:
    raw = pd.read_csv(uploaded)
    currency = st.selectbox("Price currency", ["USD", "PKR"], index=0)
    new_days = st.number_input("New-arrival window (days)", min_value=1, max_value=180, value=30)
    if currency == "USD":
        bands = [("Under $50", 50), ("$50–$89.99", 90), ("$90–$129.99", 130), ("$130+", float("inf"))]
    else:
        bands = [("Under PKR 5,000", 5000), ("PKR 5,000–9,999", 10000), ("PKR 10,000–19,999", 20000), ("PKR 20,000+", float("inf"))]

    prepared, c_collection, c_product, c_type, c_campaign = prepare_data(raw, currency, int(new_days), bands)
    prepared["_collection_name"] = prepared[c_collection].fillna("").astype(str)
    collections = sorted(prepared["_collection_name"].dropna().unique().tolist())

    st.success(f"Loaded {len(raw):,} rows across {len(collections):,} collections.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Products / rows", f"{len(raw):,}")
    m2.metric("Collections", f"{len(collections):,}")
    m3.metric("Product types", f"{prepared['Product Type (Sort)'].nunique():,}")
    m4.metric("Campaign assigned", f"{(prepared['Campaign Assigned']=='Yes').sum():,}")

    st.subheader("1. Default bulk export")
    st.write("Runs the default score-led hybrid settings across every collection in the uploaded file.")
    default_weights = DEFAULT_WEIGHTS.copy()
    default_type_limit, default_band_limit = 2, 3
    st.caption("Default weights: Sales 30%, Size availability 20%, Campaign 20%, Inventory 15%, New arrival 15%. Consecutive limits: max 2 same Product Type; max 3 same Price Band where alternatives exist.")
    bulk = sort_collections(prepared, collections, default_weights, default_type_limit, default_band_limit)
    st.download_button("Download default bulk sorted CSV", export_csv(bulk), file_name="collection_sorting_default_bulk_export.csv", mime="text/csv", type="primary")
    with st.expander("Bulk export preview"):
        st.dataframe(bulk[[c for c in [c_collection, c_product, c_type, c_campaign, "Sort Position", "Availability Tier", "Price Band", "Merchandising Score"] if c and c in bulk.columns]].head(30), use_container_width=True)

    st.divider()
    st.subheader("2. Custom collection export")
    selected = st.multiselect("Select collection(s)", collections, default=[])
    st.write("Adjust the score weights and diversity controls for the selected collection(s).")
    c1, c2, c3 = st.columns(3)
    with c1:
        w_sales = st.slider("Sales weight", 0, 100, 30)
        w_avail = st.slider("Size availability weight", 0, 100, 20)
    with c2:
        w_campaign = st.slider("Campaign priority weight", 0, 100, 20)
        w_inventory = st.slider("Inventory depth weight", 0, 100, 15)
    with c3:
        w_new = st.slider("New arrival weight", 0, 100, 15)
        max_type = st.number_input("Max consecutive same Product Type (0 = off)", 0, 10, 2)
        max_band = st.number_input("Max consecutive same Price Band (0 = off)", 0, 10, 3)

    custom_weights = {
        "Last 30 days sales": w_sales,
        "Size availability": w_avail,
        "Campaign priority": w_campaign,
        "Inventory depth": w_inventory,
        "New arrival": w_new,
    }
    st.caption(f"Total weight: {sum(custom_weights.values())}%. Weights are automatically normalized during scoring.")
    if selected:
        custom = sort_collections(prepared, selected, custom_weights, int(max_type), int(max_band))
        st.download_button("Download custom collection CSV", export_csv(custom), file_name="collection_sorting_custom_export.csv", mime="text/csv")
        st.dataframe(custom[[c for c in [c_collection, c_product, c_type, c_campaign, "Sort Position", "Availability Tier", "Price Band", "Merchandising Score"] if c and c in custom.columns]].head(50), use_container_width=True)
    else:
        st.info("Select at least one collection to enable the custom export.")

    st.divider()
    st.subheader("Data checks")
    missing = []
    for key in ["collection", "product", "in_stock", "total_sizes", "sales", "inventory"]:
        if find_col(raw, key) is None:
            missing.append(key)
    if missing:
        st.warning("Some expected fields are missing: " + ", ".join(missing))
    st.caption("All source rows are retained. Products are sorted within each collection; the engine does not delete products.")
except Exception as e:
    st.error(str(e))
    st.stop()
