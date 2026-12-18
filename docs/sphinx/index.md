```{image} _images/hefty_logo_white_rev3.png
:alt: hefty_logo_white_rev3.png
:width: 400px
```

# hefty: energy forecasting tools
Some (relatively) lightweight short-term **e**nergy **f**orecasting **t**ools for solar, wind, and load. 

This package currently includes solar and wind tools, but may expand one day to include electric load. Forecasts can be created using the following Numerical Weather Prediction (NWP) and Machine Learning Weather Prediction (MLWP) models:
- NOAA GFS
- NOAA GEFS
- NOAA HRRR
- ECMWF IFS (open data version)
- ECMWF AIFS
- ECMWF CAMS version of IFS* (a.k.a. "IFS-COMPO")

A detailed pvlib-based PV weather-to-power model is included: {py:func}`hefty.pv_model.model_pv_power`.

See the {ref}`user_guide` for {ref}`installation <installation>` instructions, {ref}`troubleshooting <troubleshooting>`, more details on {ref}`models <supported_forecast_models>`, and more. See the {ref}`reference` for full API documentation.

The {py:mod}`hefty.custom` module is intended to help with getting forecasts of "custom" weather parameters, not necessarily specific to wind or solar, which migh be useful for load forecasting. Note that this function does not have as many features as the solar- and wind-specific functions.


_*CAMS IFS is only available via {py:func}`hefty.solar.get_solar_forecast`, and it requires `cdsapi` to be installed and the user needs an API key (see https://ads.atmosphere.copernicus.eu/how-to-api and the CAMS example notebook in `examples/cams_example.ipynb`)._

## Data attribution
### ECMWF
If you use models from ECMWF, you may need to include attribution language with the results. 

For IFS and AIFS open data (`model='ifs'` or `model='aifs'`), please see the [ECMWF license terms](https://apps.ecmwf.int/datasets/licences/general/). For the CAMS version of IFS (`model='cams'`), please see the *References* and *License* sections of the [CAMS global atmospheric composition forecasts](https://ads.atmosphere.copernicus.eu/datasets/cams-global-atmospheric-composition-forecasts?tab=overview) page. 

<br>
A possible example attribution for IFS and AIFS:
<details>
<summary>[<i>Click to expand example IFS and AIFS attribution</i>]</summary>

> This document/data/output/Results is/are based on data and products of the European Centre for Medium-Range Weather Forecasts (ECMWF). © 2026 European Centre for Medium-Range Weather Forecasts (ECMWF), www.ecmwf.int. This data is published under a Creative Commons Attribution 4.0 International (CC BY 4.0). https://creativecommons.org/licenses/by/4.0/.  ECMWF does not accept any liability whatsoever for any error or omission in the data, their availability, or for any loss or damage arising from their use.
>
>ECMWF Data have been modified using the functions included in the hefty Python package (e.g., interpolation to hourly values).
</details>

<br>
A possible example attribution and citation for the CAMS version of IFS:
<details>
<summary>[<i>Click to expand example CAMS IFS attribution</i>]</summary>

> Contains modified Copernicus Atmosphere Monitoring Service information [2026]. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.  © 2026 European Centre for Medium-Range Weather Forecasts (ECMWF), www.ecmwf.int. This data is published under a Creative Commons Attribution 4.0 International (CC BY 4.0). https://creativecommons.org/licenses/by/4.0/.
>
> Copernicus Atmosphere Monitoring Service (2021): CAMS global atmospheric composition forecasts. Copernicus Atmosphere Monitoring Service (CAMS) Atmosphere Data Store, DOI: 10.24381/04a0b097 (Accessed on DD-MMM-YYYY).
</details>


## References
This project uses several Python packages, including pvlib, an open-source solar PV modeling package [1, 2], and Herbie [3, 4], a package for accessing weather forecast data from NOAA. {py:mod}`hefty.pv_model` (with the {py:func}`hefty.pv_model.model_pv_power` function used here) comes from [5] which leverages some functions from [6]. 

```{image} _images/pvlib_powered_logo_horiz.png
:alt: pvlib_powered_logo_horiz.png
:width: 200px
```

[1] Anderson, K., Hansen, C., Holmgren, W., Jensen, A., Mikofski, M., and Driesse, A. “pvlib python: 2023 project update.” Journal of Open Source Software, 8(92), 5994, (2023). [DOI: 10.21105/joss.05994](http://dx.doi.org/10.21105/joss.05994). \
[2] [https://github.com/pvlib/pvlib-python](https://github.com/pvlib/pvlib-python) \
[3] Blaylock, B. K. (2025). Herbie: Retrieve Numerical Weather Prediction Model Data (Version 2025.3.1) [Computer software]. [DOI: 10.5281/zenodo.4567540](https://doi.org/10.5281/zenodo.4567540) \
[4] [https://github.com/blaylockbk/Herbie](https://github.com/blaylockbk/Herbie) \
[5] [https://github.com/williamhobbs/pv-system-model](https://github.com/williamhobbs/pv-system-model) \
[6] Hobbs, W., Anderson, K., Mikofski, M., and Ghiz, M. "An approach to modeling linear and non-linear self-shading losses with pvlib." 2024 PV Performance Modeling Collaborative (PVPMC). [https://github.com/williamhobbs/2024_pvpmc_self_shade](https://github.com/williamhobbs/2024_pvpmc_self_shade)

```{toctree}
:maxdepth: 2
:hidden:

user_guide/index
reference/index
examples/index
misc/index
```
