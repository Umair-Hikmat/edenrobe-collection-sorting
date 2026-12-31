# E-commerce Collection Sorting Engine

## Run locally
1. Install Python 3.10+.
2. Extract this ZIP.
3. Open a terminal in the extracted folder.
4. Run:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
5. Open the local URL shown by Streamlit and upload your raw CSV.

## Workflows
- **Default bulk export:** sorts every collection in the uploaded raw CSV using default weights.
- **Custom collection export:** select one or more collections, adjust scoring weights and diversity limits, then export only those collections.

## Default merchandising settings
- Availability tiers: 70–100%, 50–69%, 1–49%, 0%.
- Score weights: sales 30%, size availability 20%, campaign 20%, inventory depth 15%, new arrival 15%.
- Diversity: max 2 consecutive products from the same Product Type and max 3 from the same Price Band where alternatives exist.
- Availability tier always takes precedence. Diversity constraints relax only when no eligible alternative remains.
- All input rows are retained.

## Expected raw columns
Required: Collection, Product, In-stock size count, Total sizes, Last 30 days net sale qty, Available qty.
Recommended: Product type, Campaign metafield, Publish date (UTC), Variant prices (USD).
The app supports common column-name variants; see `ALIASES` in app.py to add more.
