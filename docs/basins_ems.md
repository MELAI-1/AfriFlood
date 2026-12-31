# Four more basins, chosen where independent flood maps exist (written 2026-12-31)

This note fixes how four basins were added. It was committed **before** any
satellite data of these boxes was extracted.

## Why

Two weaknesses remained:

- **Few basins.** The blind test covered 3 basins, and the extension in
  progress brings it to 7.
- **Little independent validation.** Copernicus EMS flood maps cover only the
  Lower Shire.

Choosing new basins where EMS has mapped floods addresses both.

## Selection rule

We listed every Copernicus EMS rapid-mapping activation for a flood or storm
in Africa from 2015 onwards. Of these, we keep river or coastal floodplains that
meet two conditions:

- at least one delineation map of a flood with more than 50 km² of flooded
  area;
- no overlap with an existing box.

Each new box is the standard 1.4° × 1.2° at 0.01°. It is placed to contain the
EMS areas of interest. Nothing else entered the choice: no Sentinel-1,
Sentinel-2 or CHIRPS data of these boxes had been extracted.

| Basin | Box (W, S, E, N) | EMS maps (post-event image) |
|---|---|---|
| Niger–Benue confluence (Lokoja), Nigeria | 5.62, 7.72, 7.02, 8.92 | EMSR314 Pategi and Lokoja, 20 Sep 2018 (COSMO-SkyMed) |
| Oti River, Togo | −0.10, 9.73, 1.30, 10.93 | EMSR470 AOI01, 14 Oct 2020 (Sentinel-1) |
| Pungwe–Buzi near Beira, Mozambique | 33.90, −20.20, 35.30, −19.00 | EMSR348 Beira (COSMO-SkyMed, 16 Mar 2019) and Mafambisse (RADARSAT-2, 22 Mar 2019); EMSR346 Beira, EMSR339 Beira NW |
| Lower Limpopo, Mozambique | 32.70, −25.40, 34.10, −24.20 | EMSR495 Limpopo Mouth, 24 Jan 2021 (Sentinel-1); EMSR650 Bilene, 16 Feb 2023 (Pléiades) |

Activations considered and left out:

- **Zambezi delta** (EMSR339, EMSR346, EMSR348 at Quelimane and Chinde): the
  maps cover towns, with less than 10 km² of flood.
- **Lake Kyoga, Uganda** (EMSR438, EMSR446): lake-level flooding, not a
  floodplain.
- **Borno, Nigeria** (EMSR753) and **Port Sudan** (EMSR750): dam failures.
- **Madagascar**: cyclone damage, mostly in towns.
- **Niger** (EMSR235, EMSR466): near Niamey and Dosso, where the
  Niamey box fails the radar screen.

Same-sensor maps (Sentinel-1) are reported as consistency checks, not as
independent validation, as for the Lower Shire.

## What happens to each basin (fixed now)

1. **Extraction and labels.** Extract 2015–2025 with the same code and
   settings as the first ten basins (`scripts/extract_ee.py`,
   `scripts/build_real_cube.py`).
2. **Label-bias measurement and radar tier.** Measure label bias and assign the
   radar tier with the unchanged rules (`scripts/africa_summary.py`). These
   basins join the label-bias table whatever their results.
3. **Blind test, for basins that pass.** Basins whose radar passes the
   false-alarm screen (tier *screened* or *corroborated*) enter the 2026 blind
   test:
   - a network and gradient boosting are trained with the frozen settings;
   - both are frozen in a new manifest, `docs/blind_test_2026_ems.json`,
     committed before the 2026 extraction of these basins;
   - scoring follows the [first blind test's rules](blind_test_2026.md#rules)
     and the [extension's outcomes](blind_test_2026_ext.md#outcomes).
4. **Excluded basins** (radar fails the screen) are reported in the label-bias
   table and get no forecast.
5. **EMS validation.** Every basin with an EMS map, including Shabelle
   (EMSR404, Pléiades, 3 Nov 2019), is scored by `scripts/validate_ems.py`
   with its fixed rules.

## Known limits, stated in advance

- **Older EMS maps may fall in a gap.** Some maps (2018–2019) predate dense
  Sentinel-2 coverage, or fall between Sentinel-1 passes. A map with no image of
  ours within ±3 days is reported as "not seen".
- **Same-sensor maps** (Oti, Limpopo Mouth) cannot show independent accuracy.
