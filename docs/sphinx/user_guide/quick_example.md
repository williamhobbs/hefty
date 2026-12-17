# Quick example

Here's a quick example of getting a solar resource data forecast using {py:func}`hefty.solar.get_solar_forecast`, assuming you have already determined the dates/times needed (see [Handling dates and times](handling_dates_and_times.md)):

```python
from hefty.solar import get_solar_forecast

latitude = 33.5
longitude = -86.8
init_date = '2024-06-05 6:00' # datetime the forecast model was initialized
resource_data = get_solar_forecast(
    latitude,
    longitude,
    init_date,
    run_length=18, # 18 hours are included in the forecast
    lead_time_to_start=3, # forecast starts 3 hours out from the init_date
    model='hrrr', # use NOAA HRRR
)
resource_data[
    ['ghi','dni','dhi','temp_air','wind_speed']
              ].plot(drawstyle='steps-mid')
```

with this output:

```{image} ../_images/output.png
:alt: example output plot
:width: 500px
:align: left
```

> Note: hefty defaults to **center (midpoint) of interval timestamps for outputs**, which is why we used the `drawstyle='steps-mid'` option when plotting.