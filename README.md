# St. Louis Urban Degradation: Storm Damage and Neglect from Aerial Imagery

Building-by-building maps of two kinds of damage in St. Louis, Missouri:

1. **Storm damage** from the **May 16, 2025 EF3 tornado**, graded 0 to 4 by a Siamese neural network that compares a *before* photo (NAIP) with an *after* photo (Surdex aerial, May 17, 2025).
2. **Neglect damage** (slow decay of abandoned buildings), graded 0 to 3 by an image model trained on hand-graded roof photos, with near-infrared NDVI as an extra signal for plants growing on and around roofs.

Both models grade the **same set of building footprints**, joined on a permanent building ID (`bid`), so the results combine into one map: *fine*, *storm damaged*, *neglect damaged*, or *both*.

The workflow runs in **Google Colab** (Python notebooks) and the **Google Earth Engine** Code Editor (JavaScript), with all intermediate files kept in one Google Drive folder.

---

## Why two models

Tornado damage is sudden; dereliction is slow. A before/after pair taken days apart shows a wind-damaged roof (exposed decking, debris, blue tarps) but cannot show ten years of decay (a sagging, darkening roof, plants on it, an overgrown yard). So the two questions get separate models, labels and inputs:

| | Tornado model (steps 1 to 3) | Neglect model (steps 4 and 5) |
|---|---|---|
| Question | Did the May 16, 2025 tornado damage this building? | How damaged is this building from neglect? |
| Imagery | Before: NAIP (newest year before the storm). After: Surdex aerial, May 17, 2025. RGB only. | Surdex aerial, May 17, 2025: RGB plus near-infrared (NDVI) |
| Labels | National Weather Service damage survey (Damage Assessment Toolkit) | About 300+ buildings graded by hand from the photos |
| Extra input | Sentinel-1 radar change, summarized to 100 m "hit zones" | Roof and yard NDVI |
| Scale | 0 none, 1 slight, 2 moderate, 3 severe, 4 destroyed | 0 roof intact, 1 roof damaged, 2 partly collapsed, 3 roofless or gone |

Buildings inside the tornado's damage outline (plus a margin) are **not graded for neglect**, so storm damage is never mistaken for decay.

---

## Pipeline

```mermaid
flowchart TD
    S0[Step 0<br/>Building footprints + bid] --> S1
    S0 --> S4
    S1[Step 1<br/>Tornado labels from NWS survey<br/>+ post-storm aerial tiles] --> S3
    S2[Step 2 - Earth Engine<br/>NAIP before image<br/>+ Sentinel-1 radar hit zones] --> S3
    S3[Step 3<br/>Siamese tornado damage model] --> S6
    S4[Step 4<br/>Hand-grade neglect labels<br/>+ vacancy records, storm area] --> S5
    S5[Step 5<br/>Neglect damage model] --> S6
    S6[Step 6<br/>Combined map] --> S7[Step 7<br/>Damage percentages]
```

| Step | File | Runs in | What it does |
|---|---|---|---|
| 0 | `step0_building_footprints.ipynb` | Colab (no GPU) | Downloads [Overture Maps](https://overturemaps.org) building footprints for the study area and assigns each a permanent `bid`. **Run once, before anything else.** |
| 1 | `step1_tornado_labels.ipynb` | Colab (no GPU) | Pulls the NWS Damage Assessment Toolkit survey points for the tornado, converts degree of damage (FR12 DOD) to a 0 to 4 grade, snaps points to footprints, samples grade-0 buildings outside the path, and downloads the Surdex post-storm aerial tiles. |
| 2 | `step2_tornado_before_image_and_radar_zones.js` | Earth Engine | Exports the NAIP *before* mosaic (newest year at each spot) and an area-level Sentinel-1 radar layer (VV change, optional coherence loss, hit-zone flag). |
| 3 | `step3_tornado_siamese_model.ipynb` | Colab (GPU) | Trains a shared-weight ResNet Siamese network on before/after chips plus radar values, evaluates on held-out 500 m blocks, and grades every building. |
| 4 | `step4_condition_labels.ipynb` | Colab (no GPU) | Downloads vacancy records and the NWS storm outline, draws a stratified sample of buildings, and provides a click-to-grade tool for labelling neglect from the photos. |
| 5 | `step5_neglect_model.ipynb` | Colab (GPU) | Trains a ResNet-18 on the hand grades (RGB + NDVI + footprint mask), reports test-set accuracy, and grades every building in the photo coverage outside the storm area. |
| 6 | `step6_combined_map.ipynb` | Colab (no GPU) | Joins both models and the vacancy records on `bid`, writes GeoPackage / CSV / shapefile outputs, and builds interactive HTML maps. |
| 7 | `step7_damage_percentages_cell.py` | Colab cell (optional) | Prints the percentage of buildings in each damage category for a write-up. |

### Helper cells

These are pasted into a notebook cell rather than run on their own:

| File | Use |
|---|---|
| `step3_load_saved_model_cell.py` | Run instead of section 9 of step 3 to load a trained model from Drive rather than retrain. |
| `step3_presentation_grid_cell.py` | Makes a clean, 300 dpi before/after chip grid for slides. |
| `step3_red_outline_chips_cell.py` | Before/after chips with building outlines in red, plus outline-only PNG/SVG overlays for slides. |
| `qgis_styles/combined_class.qml`, `qgis_styles/neglect_grade.qml` | QGIS layer styles for the step 6 output (four-class map and neglect gradient). |

---

## Methods in brief

**Tornado labels (step 1).** Survey points for one- and two-family homes (FR12) are mapped to grades by what is visible from above: DOD 1 to 3 → slight, 4 → moderate, 5 to 7 → severe, 8 to 10 → destroyed. Points outside a footprint snap to the nearest building within a set distance, but are dropped when a second building is almost as close (common in row housing). Undamaged (grade 0) examples are sampled from buildings 300 to 2,000 m from any survey point.

**Tornado model (step 3).** Following the xView2 baseline and Holail et al. (2024), one ResNet encoder sees both dates. The head classifies from before features, after features, their absolute difference, and the building's radar cell values. Each chip has R, G, B and a footprint mask channel. The loss is class-weighted cross-entropy plus an ordinal penalty, so calling a destroyed home "slight" costs more than calling it "severe". Destroyed homes are rare, so they can be oversampled, augmented, up-weighted and given a probability cut-off. Train, validation and test sets are split by **500 m blocks**, not by building, so neighbouring look-alike houses do not leak between sets.

**Neglect labels (step 4).** Buildings are sampled across strata of the St. Louis vacancy score (occupied, four score bands, condemned) so damaged roofs appear often enough to learn from. Vacancy data only decides *which* buildings are shown; the grade is whatever the photo shows. A re-check tool measures how consistent the grader is with themselves, which sets a ceiling for the model.

**Neglect model (step 5).** An ImageNet-pretrained ResNet-18 sees RGB, NDVI and a footprint mask, with rotation, flip and colour augmentation and class weighting. Prediction runs tile by tile and resumes where it left off if Colab disconnects.

**Combined map (step 6).** Each building gets a storm grade, a neglect grade (or a status saying why it has none: `storm area` or `no imagery`), roof and yard NDVI, vacancy record columns, and one overview class:

| Class | Rule |
|---|---|
| fine | neither rule below |
| storm damaged | storm grade ≥ 2 |
| neglect damaged | neglect grade ≥ 2 |
| both | both rules |

---

## Data sources

| Data | Source | Used in |
|---|---|---|
| Building footprints | [Overture Maps Foundation](https://overturemaps.org) buildings theme | Step 0 |
| Tornado damage survey | NOAA / NWS Damage Assessment Toolkit (public ArcGIS feature service), St. Louis office (LSX) | Steps 1, 4 |
| Post-storm aerial photos | Surdex, flown May 17, 2025 (public ArcGIS image service, ~8 cm, RGB + NIR) | Steps 1, 4, 5 |
| Pre-storm aerial photos | USDA NAIP via Google Earth Engine | Step 2 |
| Radar | Copernicus Sentinel-1 GRD via Google Earth Engine; optional coherence from ASF HyP3 | Step 2 |
| Vacancy records | St. Louis Vacancy Collaborative open data, City of St. Louis parcels | Steps 4, 6 |
| City boundary (optional) | US Census TIGER/Line places | Step 7 |

Check each source's terms before redistributing any of its data. This repository contains code only.

---

## Getting started

### Requirements

- A Google account with **Google Drive** and **Google Colab** (a GPU runtime for steps 3 and 5)
- A **Google Earth Engine** account and Cloud project (step 2, and optional map display)
- Optional: **QGIS** 3.34+ to view the outputs with the included styles

Each notebook installs what Colab lacks in its first cell (for example `rasterio`, `pyogrio`, `overturemaps`). The main libraries are `geopandas`, `shapely`, `rasterio`, `numpy`, `pandas`, `scikit-learn`, `torch` and `torchvision`.

### Running it

All files are read from and written to the Drive folder `MyDrive/stl_degradation` (set by `DATA_DIR` at the top of each notebook).

1. **Step 0.** Open in Colab, *Runtime > Run all*. Upload the resulting `stl_buildings_for_gee.zip` to Earth Engine as a table asset named `stl_buildings`. Do not re-run after labelling starts, or the building IDs will change.
2. **Step 1.** Run all. Downloads survey labels and post-storm photo tiles.
3. **Step 2.** Paste into the [Earth Engine Code Editor](https://code.earthengine.google.com), press *Run*, then start each export in the *Tasks* tab. Files land in Drive.
4. **Step 3.** Run with a GPU. Settings for destroyed homes are explained in section 2 of the notebook.
5. **Step 4.** Run, then grade buildings in the click tool (progress is saved; you can stop and resume). Aim for at least 30 buildings per grade; the notebook explains how to add a top-up sample.
6. **Step 5.** Run with a GPU.
7. **Step 6.** Run all. Outputs go to `combined_results/`.
8. **Step 7** (optional). Paste into any Colab notebook after mounting Drive.

Steps 1 to 3 and steps 4 to 5 do not depend on each other and can be run in either order.

### Main outputs

| File (in Drive) | From | Contents |
|---|---|---|
| `stl_buildings.gpkg` | Step 0 | All footprints with `bid` |
| `graded_buildings_tornado.gpkg` | Step 1 | Survey-labelled training buildings |
| `tornado_results/tornado_predictions.csv` | Step 3 | Storm grade, score and confidence per building |
| `condition_labels/stl_condition_labels.gpkg` | Step 4 | Hand-graded neglect labels with train/test split |
| `neglect_results/neglect_predictions.csv` / `.gpkg` | Step 5 | Neglect grade, class probabilities, roof/yard NDVI |
| `combined_results/stl_combined_damage.gpkg` / `.csv` / `_for_gee.zip` | Step 6 | Everything joined on `bid`, plus interactive HTML maps |

---

## Limitations

- **Labels set the ceiling.** The tornado model learns the NWS surveyors' grades as seen from above; light damage (DOD 1 to 3) is mostly on walls and windows and often invisible from the air, so grades 0 and 1 are easily confused. The neglect model can only be as consistent as the person who graded the training set.
- **Few destroyed homes.** Only about 70 surveyed homes are destroyed, so per-grade scores for grade 4 move a lot with each test home.
- **Radar can flatter grade 0.** Grade-0 training buildings come from outside the damage path, where radar shows nothing. Step 3 reports scores with and without radar to check how much the model leans on location.
- **Coverage gaps.** The Surdex flight does not cover all of the city (most of south St. Louis is outside it). Those buildings have no neglect grade (`no imagery`), which is not the same as grade 0.
- **Vacancy is data, not a prediction.** Vacancy records are joined in for comparison only; no model predicts vacancy.

Check the test-set numbers from steps 3 and 5, and spot-check each grade on the photos, before quoting building counts.

---

## Repository layout

```
.
├── README.md
├── step0_building_footprints.ipynb
├── step1_tornado_labels.ipynb
├── step2_tornado_before_image_and_radar_zones.js
├── step3_tornado_siamese_model.ipynb
├── step3_load_saved_model_cell.py
├── step3_presentation_grid_cell.py
├── step3_red_outline_chips_cell.py
├── step4_condition_labels.ipynb
├── step5_neglect_model.ipynb
├── step6_combined_map.ipynb
├── step7_damage_percentages_cell.py
├── qgis_styles/
│   ├── combined_class.qml
│   └── neglect_grade.qml
└── previous/          # earlier dated versions of the notebooks and scripts (archive)
```

---

## References

- Holail, S., et al. (2024). *National Science Review*, 11, nwae304. (Siamese before/after building damage classification approach followed in step 3.)
- Gupta, R., et al. (2019). xBD: A Dataset for Assessing Building Damage from Satellite Imagery (xView2 challenge baseline).
- NOAA National Weather Service. Damage Assessment Toolkit; Enhanced Fujita scale damage indicators and degrees of damage.
