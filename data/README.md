# Data organization

`raw/` holds immutable downloads and the shared sampled base; `external/` holds other downloaded evaluation datasets. Use `interim/` for intermediate transformations, duplicate groups, indices, removed IDs, and substring spans. Use `processed/` for final training variants and evaluation splits. These directories are ignored by Git.

Keep small provenance records in `manifests/`. For each dataset or variant, record a stable ID, source and version, access and license notes, parent dataset ID, sampling/splitting method and seed, processing code revision and configuration, document and token counts, tokenizer and counting method, checksums where feasible, and a durable storage location. For deduplication, also record parameters and references to the removed-item records. Avoid committing corpus text or credentials in manifests.

Do not assume a fixed split or deduplication order: document the actual choices and ensure all conditions are derived from the same sampled base.
