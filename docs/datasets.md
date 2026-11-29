# Dataset plan, access, and licensing

## Principles

No datasets are bundled. The manifest in `configs/data/sources.yaml` is a
planning aid, not proof that all sources are accessible, temporally compatible,
licensed for redistribution, or suitable as labels. Before download, freeze
the exact product, release, access route, terms snapshot, retrieval date, spatial
resolution, time range, and processing version. Keep terms and attribution with
each derived product. Do not put credentials, restricted data, or sensitive
partner records in Git or public DVC remotes.

Create a **label and observation model**, not only a feature table. A cell-time
can be event-positive, confidently event-negative, or unobserved/ambiguous.
Cloud-obscured imagery, missing gauges, sparse event archives, or unavailable
reports must not be encoded as dry/no flood. Store source-specific visibility
masks, label provenance, event ID, date uncertainty, footprint quality, and
adjudication status.

## Source inventory

| Source | Intended role and temporal/spatial notes | Access | License / redistribution handling |
|---|---|---|---|
| CHIRPS daily / monthly (Digital Earth Africa or CHC) | Rainfall; daily at about 0.05° for CHIRPS v2; monthly is an aggregation. CHC notes CHIRPS v3 is available and v2 production ends after Dec 2026. Extreme rainfall bias and station blending need scrutiny. | [CHC data page](https://www.chc.ucsb.edu/data/chirps), [CHC data files](https://data.chc.ucsb.edu/products/CHIRPS-2.0/); DEA service if available. | CHC describes CHIRPS v2 as public domain / CC0 to the extent possible. Re-check the selected v3/provider terms and cite source. Pin one version per experiment. |
| ERA5 / ERA5-Land | Reanalysis weather predictors, not observations; ERA5-Land is land-focused. Forecasting must only use information available at issue time; reanalysis hindsight fields can leak future information. | [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/), registration/API. | Product-specific Copernicus licence and attribution apply; archive terms and retrieval metadata. |
| Sentinel-2 L2A | Optical surface reflectance / water-context covariate, irregular revisit and cloud contamination; generally not a direct 1–7 day forecast driver unless available by issue time. | [Copernicus Data Space](https://dataspace.copernicus.eu/), APIs; possible DEA catalog access. | Copernicus Sentinel terms; verify redistribution, attribution, and derived-product conditions. |
| Digital Earth Africa WOfS | Historical water observations / contextual labels. WOfS is observation-derived and can miss short-lived, cloudy, vegetated, or narrow floods; not complete ground truth. | [DEA Explorer](https://explorer.digitalearth.africa/) and product catalog/API. | Verify product metadata and service terms at retrieval; do not infer an unlisted license. |
| Copernicus DEM GLO-30 / GLO-90 or SRTM | Terrain and drainage covariates. Copernicus DEM is a DSM; record that vegetation/buildings may contribute to elevations. | [Copernicus DEM](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM); registration and API/bulk paths may apply. | Copernicus reports GLO-30/GLO-90 free worldwide access and specifies source attribution. SRTM terms differ by distribution route; choose one and retain terms. |
| HydroSHEDS | Rivers, basins, flow direction, upstream area. Scale and source age limit urban drainage inference. | [HydroSHEDS](https://www.hydrosheds.org/) product downloads. | Review product-specific terms and attribution; do not assume all HydroSHEDS derivatives have identical conditions. |
| ESA WorldCover / Dynamic World | Land-cover covariate; class definitions and vintages differ. Dynamic World availability and terms are platform/product-specific. | [ESA WorldCover](https://esa-worldcover.org/); Dynamic World via its official Google Earth Engine dataset/catalog. | Check selected release's license (WorldCover releases are published with CC BY 4.0 terms) and attribution; check Dynamic World terms separately. |
| WorldPop / GHSL / Meta HRSL | Exposure denominator/covariate, not flood hazard. Modeled population is uncertain and years/resolutions differ. Choose one primary source; others are sensitivity analyses only. | [WorldPop](https://www.worldpop.org/), [GHSL](https://human-settlement.emergency.copernicus.eu/), or official HRSL portal. | Licenses vary by product/version. Review and archive the product-specific license; do not redistribute Meta HRSL without verifying current conditions. |
| OpenStreetMap | Roads, buildings, places, waterways and essential-service proxy features. Completeness varies geographically and temporally. | [OSM](https://www.openstreetmap.org/), Overpass or regional extracts. | ODbL 1.0 attribution and share-alike obligations may apply to databases/derivatives. Consult legal review before publishing derived extracts. |
| Dartmouth Flood Observatory (DFO) | Candidate event inventory; event dates and footprints have uncertainty, and archive coverage is not exhaustive. | [DFO](https://floodobservatory.colorado.edu/) archive / published records. | Confirm dataset access and redistribution rights with provider. Do not mirror event tables or assert a reuse license without confirmation. |
| MODIS / VIIRS flood products | Satellite flood extent evidence; sensor revisit, cloud, detection algorithm, and product-specific error. Use as a noisy observation source with its own mask. | [NASA Earthdata](https://www.earthdata.nasa.gov/) and product-specific catalog pages. | NASA data are often openly accessible, but verify the chosen product's terms, citation, and any partner restrictions. |
| Cameroon local validation | Independent gauges, event reports, flood footprints, road closures, and impact records can validate local utility. | Obtain via Cameroon research, hydrometeorological, municipal, civil-protection, or humanitarian partners. | Not assumed available. Require a signed agreement, privacy/legal review, permitted use, retention plan, and publication permissions before inclusion. |

### Public source checks

- CHC's current CHIRPS page states that CHIRPS v3 is available and v2 production
  ends after December 2026; it describes v2 as public domain and documents v2
  direct download routes.
- Copernicus Data Space describes GLO-30/GLO-90 worldwide access as free and
  gives attribution and access requirements; this is a DSM, not a bare-earth DTM.
- Dynamic Earth Africa product catalog metadata, Copernicus CDS terms, DFO terms,
  and all product-level license statements must be checked at actual retrieval.

## Acquisition and processing workflow

1. Select the forecast grid and issue time in consultation with users and data
   resolution; do not resample 10–30 m assets to imply equivalent forecast skill.
2. Freeze data product versions and source terms. Store STAC item IDs, checksums,
   retrieval timestamps, spatial transforms, units, and temporal availability.
3. Build a source-aligned observation mask per cell/time. Track missing data,
   cloud, sensor non-detection, and out-of-coverage separately.
4. Harmonize predictor data to a fixed analysis grid with documented aggregation;
   preserve native-resolution indicators and avoid false precision.
5. Build event labels from multiple evidence streams. Use a written event
   adjudication protocol with uncertain onset/extent and at least two reviewers
   for the Cameroon deep case if feasible.
6. Derive event-negative samples only where source coverage and event reporting
   support negative evidence; otherwise mark as unlabeled.
7. Split by spatial blocks/country/region and time **before** fitting scalers,
   imputation, feature selection, or label thresholds.
8. Version manifests, code, split IDs, and derived-data hashes with DVC. Keep
   private/restricted data in access-controlled storage; publish only permitted
   derivative metadata.

## Cameroon local data acquisition checklist

- Identify custodians and operational definitions (flood depth, extent, impacts,
  warnings, closures).
- Confirm coordinate/time standards, date precision, positional accuracy,
  missingness, and historical coverage.
- Obtain data-use, privacy, retention, publication, and derivative-data terms.
- Test coverage in coastal/urban, riverine, and northern Sahelian strata.
- Never infer availability from an agency name or public web presence; absence of
  a response means not acquired.

