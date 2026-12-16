# Local disk space

hefty keeps copies of downloaded grib files on your local storage (unless you use `priority='dynamical'`), using the directory configured by Herbie for storing files. See Herbie documentation here for details [https://herbie.readthedocs.io/en/stable/user_guide/configure.html](https://herbie.readthedocs.io/en/stable/user_guide/configure.html). The default `~\data` folder on Windows is `C:\Users\[username]\data`. 

This can take up several GB of disk space for large datasets, e.g., for IFS Ensemble forecasts. To delete files immediately after processing, use the input parameter `remove_gribs=True`. 