# HHV M0 fixture

`hhv-small.json` contains three real products. It was manually prepared on 2026-12-05 from
public HHV pages using factual fields and short paraphrases, not a retailer feed or scraper.
`snapshot_at` records the fixture capture date at day granularity, represented as UTC midnight;
the accessible page content may itself be cached. Prices are illustrative historical snapshots
and must not be presented as live offers. Listed size choices did not establish per-size stock,
so `sizes` is null. Images are empty until verified image references are acquired.

Sources:

- [S/S Chase T-Shirt](https://www.hhv.de/en/clothing/item/carhartt-wip-s-s-chase-t-shirt-black-gold-820399)
- [L/S Chase T-Shirt](https://www.hhv.de/en/clothing/item/carhartt-wip-l-s-chase-t-shirt-black-gold-820407)
- [Simple Pant Denison Twill](https://www.hhv.de/en/clothing/item/carhartt-wip-simple-pant-denison-twill-black-rinsed-459177)

This fixture represents no assumed user taste. Its three dark items are too homogeneous for
a meaningful preference benchmark. Replace it with a permitted product feed/manual catalog
containing 10–30 diverse items for M0 semantic evaluation, then 300–1,000 for M1.

The adapter accepts JSON lists or CSV with these columns: `product_id`, `source`, `url`,
`title`, `description`, `brand`, `category`, `price`, `currency`, `sizes`, `color`, `material`,
`fit`, `images`, `visual_description`, `visual_provenance`, `snapshot_at`. Optional fields may
be omitted. CSV list/dict fields use JSON strings. Unknown fields fail validation. No collection
or URL scraping is enabled yet, and no access restrictions were bypassed.
