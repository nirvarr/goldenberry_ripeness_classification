# Data Acquisition & Permission Workflow

This document defines the standard operating procedure for collecting goldenberry imagery from the web while maintaining full compliance with licensing and IJCV reproducibility expectations.

## 1. Source Discovery
- Identify candidate sites using search operators (e.g., `"golden berry" ripe`, `physalis peruviana farm`).
- Record each candidate in `data/metadata/source_registry.csv` with URL, owner contact, licensing signals, and screenshot evidence.
- Exclude sources with explicit prohibitions against scraping or redistribution.

## 2. License Verification
- Review site terms-of-use and image-level licensing metadata.
- Classify license status: `public_domain`, `creative_commons`, `commercial`, `unknown`, `restricted`.
- For `unknown` or `restricted`, proceed only after explicit written permission.

## 3. Permission Request & Logging
- Generate individualized permission emails using the template in `permission_request_template.md`.
- Send requests from the project email account; include project overview, usage scope (research + publication), and statement that manual labeling will be performed in-house.
- Log all outgoing requests in `docs/permissions/permission_requests.csv` with timestamps.
- Archive responses (PDF or text) under `docs/permissions/correspondence/<source_id>/`.

## 4. Approval Gate
- Only ingest images into the labeling queue after written approval or when license unequivocally allows it (e.g., CC-BY with attribution plan documented).
- Update `permission_requests.csv` with response status (`approved`, `denied`, `pending`) and obligations (attribution text, usage restrictions).
- Capture signed agreements in the same folder.

## 5. Scraping & Audit Trail
- For approved sources, execute the scraping pipeline configured in `configs/data/sources/<source_id>.yaml`.
- Store raw assets under `data/raw/<source_id>/` with a JSON sidecar containing URL, retrieval timestamp, hash, and license.
- Append ingestion events to `data/metadata/audit_log.csv`.

## 6. Manual Labeling Intake
- Prior to labeling, verify that each image has `approved` status in the metadata table.
- Tag ambiguous items with `requires_clarification`; defer to follow-up communication if needed.

## 7. Periodic Compliance Review
- Weekly review to confirm no assets without explicit permissions have entered downstream splits.
- Quarterly audit summarizing number of sources, approval percentages, and any outstanding obligations—include in the final paper’s appendix.

## 8. Retraction Protocol
- If a source revokes permission, immediately quarantine related assets (`data/raw/quarantine/<source_id>/`).
- Recompute dataset splits excluding affected samples and document the change log.

Maintaining these logs and artifacts is mandatory for IJCV reproducibility and ethical compliance.
