(example_notebooks)=
# Example notebooks

The [examples](https://github.com/williamhobbs/hefty/tree/main/examples) folder in the [hefty repository](https://github.com/williamhobbs/hefty/) contains several example Jupyter notebooks. Also see the [Examples](../examples/index) section here in the docs.

- [solar_example.ipynb](https://github.com/williamhobbs/hefty/blob/main/examples/solar_example.ipynb): Example with multiple weather models, and includes power modeling with `model_pv_power()`.
- [more_solar_examples.ipynb](https://github.com/williamhobbs/hefty/blob/main/examples/more_solar_examples.ipynb): Expanded examples, including multiple sites and multiple forecast initialization times.
- [cams_example.ipynb](https://github.com/williamhobbs/hefty/blob/main/examples/cams_example.ipynb): Solar resource forecasting with CAMS IFS.
- [ensemble_example.ipynb](https://github.com/williamhobbs/hefty/blob/main/examples/ensemble_example.ipynb): Examples of multi-member ensembles with IFS, AIFS, and GEFS.
- [ensemble_example.ipynb](https://github.com/williamhobbs/hefty/blob/main/examples/wind_example.ipynb): A basic wind resource forecast example using a few models, including converting the data to a format compatible with `windpowerlib`*.
- [erbs_vs_dirindex.ipynb](https://github.com/williamhobbs/hefty/blob/main/examples/erbs_vs_dirindex.ipynb): A comparison of Erbs and DIRINDEX irradiance decomposition models using SURFRAD measurements.
- [dynamical_example.ipynb](https://github.com/williamhobbs/hefty/blob/main/examples/dynamical_example.ipynb): Examples using [dynamical.org](https://dynamical.org) as a data source (`priority`), which can be about 10X faster than other options, but with just a few limitations. 
- [subhourly_output_interval.ipynb](https://github.com/williamhobbs/hefty/blob/main/examples/subhourly_output_interval.ipynb): An example using `output_interval` less than 60 minutes to show potential benefits of sub-hourly interpolation.

\* [https://github.com/wind-python/windpowerlib/](https://github.com/wind-python/windpowerlib/)