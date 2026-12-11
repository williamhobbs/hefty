.. hefty documentation master file, created by
   sphinx-quickstart on Thu Dec 10 17:20:52 2026.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

hefty
===================

Some (relatively) lightweight short-term **e**\nergy **f**\orecasting **t**\ools for solar, wind, and load.

This repository currently includes solar and wind tools, but may expand one day to include electric load. Forecasts can be created using the following Numerical Weather Prediction (NWP) and Machine Learning Weather Prediction (MLWP) models:

* NOAA GFS
* NOAA GEFS
* NOAA HRRR
* ECMWF IFS (open data version)
* ECMWF AIFS
* ECMWF CAMS version of IFS* (a.k.a. "IFS-COMPO")

A detailed pvlib-based PV weather-to-power model is included in `pv_model.py`_, ``model_pv_power()``.

.. _pv_model.py: src/hefty/pv_model.py

The `custom.py`_ module is intended to help with getting forecasts of "custom" weather parameters, not necessarily specific to wind or solar, which migh be useful for load forecasting. Note that this function does not have as many features as the solar- and wind-specific functions.

.. _custom.py: src/hefty/custom.py

\*CAMS IFS is only available via ``hefty.solar.get_solar_forecast()``, and it requires ``cdsapi`` to be installed and the user needs an API key (see https://ads.atmosphere.copernicus.eu/how-to-api and the `CAMS example notebook`_.

.. _CAMS example notebook: examples/cams_example.ipynb

Contents
--------

.. toctree::
   :maxdepth: 1
   :caption: API Reference

   utilities
   solar
   pv_model
   wind
