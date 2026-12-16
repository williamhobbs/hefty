(installation)=
# Installation

A virtual environment is strongly recommended. You can install from PyPi with:

```
pip install hefty
```

For optional dependencies to access ECMWF CAMS or use [dynamical.org](https://dynamical.org/catalog/) as a data source, you can install with:

```
pip install hefty[all]
```

or use `pip install hefty[cams]` or `pip install hefty[dynamical]` for individual dependencies (`cdsapi` for CAMS and `dynamical-catalog` and `cartopy` for dynamical.org). 

> **Note that to access CAMS, you need an API key, see [https://ads.atmosphere.copernicus.eu/how-to-api](https://ads.atmosphere.copernicus.eu/how-to-api).**

To run the example Jupyter notebooks, you also need `jupyter`:

```
pip install jupyter
```
