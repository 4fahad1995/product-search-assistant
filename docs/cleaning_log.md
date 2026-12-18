# Cleaning log: amazon.csv

Script: `src/clean_products.py`
Input: `data/raw/amazon.csv` (1,465 rows, 16 columns)
Output: `data/clean/amazon_clean.csv` (1,351 rows, 14 columns)

## Source
- Dataset: https://huggingface.co/datasets/syedjaferk/amazon_sales_dataset
- License shown on the page: Other.
- Download date: 2026-12-08
- Snapshot date: the `qid` values in `product_link` look like Unix timestamps from around 5 January 2023, so prices and counts are from then, not current.

## Steps
1. **Numeric conversion.** `discounted_price`, `actual_price`, `discount_percentage`, `rating` and `rating_count` had symbols and commas (₹, %, Indian digit grouping like 1,07,687). I stripped everything except digits and dots, then converted to numbers. `discount_percentage` is stored as 64.0, not 0.64.
2. **Bad rating value.** One `rating` was '|' (product B08L12N5H1). It was converted to null. Check: `rating` has exactly 1 null after conversion.
3. **Duplicates.** `df.duplicated()` found 0 rows because no two rows are identical in every column. Checking on `product_id` found 206 rows covering 92 ids. I kept the first row per `product_id` and removed 114 rows (1,465 down to 1,351). The removed rows differed in review text, links and `rating_count`, so which row is kept is arbitrary.
4. **Dropped columns.** `img_link`, `user_id`, `user_name`, `review_id`.
5. **Category.** Kept the full `category` path. Added `main_category` (first level, 9 values) and `sub_category` (last level, 207 values, 72 of them appear only once).

## Missing values left as null
- `rating`: B08L12N5H1 (the '|' value).
- `rating_count`: B0B94JPY2N and B0BQRJ3C47. One of them [B0BQRJ3C47] is no longer listed on the site. The file is a snapshot, so I did not fill these in from the live site and did not use 0.

## Differences between duplicate rows (checked before dropping)
- `rating_count` differed for 31 ids. The gaps were small (median 1, max 13 on a count of about 27,700), which looks like capture timing.
- `actual_price` or `discounted_price` differed for 4 ids (B096MSW6CT, B09MT84WV5, B0B5B6PQCT, B0B5LVS732). Each row's `discount_percentage` matched its own prices. For B096MSW6CT the file does not say which `actual_price` is right (1899 or 999).
- `about_product` text differed for 4 ids (B07DJLFMPS, B083342NKJ, B08CF3D7QR, B096MSW6CT). One was a truncated copy, the others were edited versions.
- Because the first row was kept, these details may differ from other captures of the same product.

## Checks in the script
- 1,351 rows, `product_id` unique, final shape (1351, 14).
- `rating` has 1 null, `rating_count` has 2 nulls.

## Known limits
- 394 rows share the same `review_id` and `review_content`, so the same review text can appear under several products. Keep this in mind when building chunks.
- Only one row per product was kept, so the review text covers one capture of the listing, not all of them.
- `main_category` is lopsided: Electronics, Home&Kitchen and Computers&Accessories hold about 97% of products. Five categories have only 1 or 2 products.
- `sub_category` is too fine-grained to use as a filter on its own.
- The dataset does not link to the fashion order data from project https://github.com/4fahad1995/ecommerce-ai-analyst.