# Goldenberry Ripeness Labeling Guidelines

## Objective
Annotate each approved image with the ripeness state of the most prominent goldenberry (Physalis peruviana) specimen.

## Classes
- `ripe`: Predominantly orange to deep golden hue, husk (calyx) often dry or open, surface glossy with minimal green tint.
- `unripe`: Green to pale yellow coloration, husk closed or green, surface matte; fruit may appear smaller or firmer.
- `ambiguous`: Lighting, occlusion, or post-harvest processing makes ripeness indeterminate.

## Labeling Protocol
1. Confirm the image’s permission status is `approved` in `data/metadata/audit_log.csv`.
2. Inspect the highest-resolution version available.
3. Use the following cues:
   - **Color saturation**: Ripe berries show RGB value dominance in red/yellow channels; unripe remain greenish.
   - **Calyx condition**: Ripe calyx is papery and open; unripe is green, sealed, or turgid.
   - **Texture**: Ripe surfaces exhibit slight translucency; unripe surfaces are opaque.
4. If multiple berries are present, label based on the majority state or crop to isolate individuals for separate entries.
5. Assign `ambiguous` if conflicting cues remain after inspection; note the reason (e.g., `motion blur`, `studio lighting`, `post-processing`).

## Quality Control
- Perform a second review within 48 hours to confirm consistency.
- Track label changes in `data/metadata/label_change_log.csv` with before/after annotation and rationale.
- Flag uncertain samples for expert consultation prior to inclusion in the training split.

## Tooling
- Labeling is conducted in Label Studio with a single-choice classification task.
- Enable zoom and color histogram plugins to aid decisions.
- Save session snapshots to document the labeling environment for reproducibility.

Adhering to these guidelines ensures consistent annotations aligned with IJCV reproducibility expectations.
