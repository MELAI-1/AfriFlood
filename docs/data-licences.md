# Data licences for the released Bénoué cube (checked 2026-11-29)

The released cube contains **derived 0.01° grids**: rain, label and mask
fractions, static channels, and the drainage graph. It contains no source
imagery. It was extracted through Google Earth Engine; each source's own terms
apply.

This is a working summary, not legal advice. Re-read each provider's terms at
release time.

| Source (Earth Engine asset) | Terms as found | What we must do |
|---|---|---|
| CHIRPS daily v2 (`UCSB-CHG/CHIRPS/DAILY`) | CHC describes v2 as public domain / CC0 (per `docs/datasets.md`; re-check). | Cite Funk et al., 2015. Note that v2 production ends after Dec 2026. |
| Sentinel-1 GRD, Sentinel-2 L2A | Free, full and open under the Copernicus Sentinel Data Legal Notice. | Include the notice "Contains modified Copernicus Sentinel data 2015–2025". |
| Copernicus DEM GLO-30 | Free worldwide licence; redistribution allowed with attribution and a liability disclaimer. | Include the notice "produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved", plus a disclaimer. Check the exact wording against the licence PDF. |
| JRC Global Surface Water v1.4 | Copernicus Programme data, free of charge without restriction of use. | Credit "Source: EC JRC/Google" and cite Pekel et al., 2016. |
| ESA WorldCover v200 | CC BY 4.0. | Include "© ESA WorldCover project / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium", and cite Zanaga et al., 2022. |
| HydroSHEDS v1 (15ACC, 03CONDEM) | WWF licence: free for non-commercial and commercial use. Distribution is allowed inside derivative products under end-user terms at least as protective. Standalone redistribution is not granted. | **Open item.** Read Appendix A of the v1.4 technical documentation before release. Our cube contains derived per-cell max flow accumulation, min conditioned DEM and a receiver graph, which is likely a derivative product. Include the credit line "This product incorporates data from the HydroSHEDS version 1 database … used herein under license." |

## Consequences for the release

- Releasing the cube under **CC BY 4.0** looks compatible with every source
  except possibly HydroSHEDS v1. Its "at least as protective" end-user clause
  may require a custom licence on the HydroSHEDS-derived channels.
- **Simplest fallback:** release those channels separately, or ship the
  extraction script so users regenerate them under their own HydroSHEDS
  licence.
- **Alternative:** HydroSHEDS v2 products are reportedly CC BY 4.0. Switching
  to v2 when it covers the region would remove the issue.
- Ship a `NOTICE` file with every attribution line above.

Sources:
- [HydroSHEDS terms](https://hydrosheds.org/terms-of-use)
- [HydroSHEDS v1.4 technical documentation](https://data.hydrosheds.org/file/technical-documentation/HydroSHEDS_TechDoc_v1_4.pdf)
- [Copernicus DEM licence](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM/resources/license/License-COPDEM-30.pdf)
- [Copernicus Sentinel data licence](https://ads.atmosphere.copernicus.eu/licences/ec-sentinel)
- [JRC GSW in Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/JRC_GSW1_4_GlobalSurfaceWater)
- [ESA WorldCover download and licence](https://worldcover2021.esa.int/download)
