# Handling dates and times

Handling dates and times can get a bit complicated when it comes to forecasts. hefty tries to match conventions used in the Solar Forecast Arbiter[^sfa], such as "_lead time to start_" and "_run length_". However, the Arbiter uses the term "_issue time_" to represent the time that a forecast is issued/delivered, but that time is not necessarily directly relevant to NWP/MLWP outputs (but it is comparable to ``available_date``, described later).

NWP/MLWP models typically have an **initialization time** (a.k.a. initialization date or datetime), which is (roughly) when the model started running, but the models can take many minutes to several hours to run and have output files posted online where hefty can access them. 

As a simplified example, assume a model:
- initialized at 00Z (midnight UTC) and 06Z, like GFS, GEFS, and IFS
- has 3 hour native interval length (like GEFS and IFS)
- and there's a 4.5 hour total delay in delivering outputs.

See the diagram below. If the current time is 07:00 UTC, and you want a forecast that covers 10:00 to 13:00 UTC, that's a desired lead time of 3 hr and a desired run length of 3 hours. Because the 06Z initialization time model run outputs will not be available until after 10:30, you will need to use the 00Z model outputs. And to get forecasted values that cover hours beginning 10:00-12:00 UTC, hefty will need to access the 9-, 12-, and 15-hour ahead outputs (labeled `f09`-`f15` below) from the 00Z forecast, which will be interpolated to hourly and will include the hours of interest.  

```
                                                 Current time
                                                      |
                                                      ↓----lead time---→|====run length===|
            |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 
Hour (UTC): 00    01    02    03    04    05    06    07    08    09    10    11    12    13    14    15
            |XXXXXXXX 00z delay XXXXXXX|        |
            |f00--------------|f03--------------|f06--------------|f09--------------|f12--------------|f15
            |         00z NWP forecast          |         
            |                                   |
            00z init_date                       |XXXXXXXX 06z delay XXXXXXX|
                                                |f00--------------|f03--------------|f06--------------|f09
                                                |         06z NWP forecast
                                                |
                                                06z init_date         
```

To help with this, hefty includes a helper function in {py:mod}`hefty.utilities` called {py:func}`adjust_forecast_datetimes<hefty.utilities.adjust_forecast_datetimes>`. Here's an example, similar to the illustration above, using GEFS:

```python
from hefty.utilities import adjust_forecast_datetimes

init_date, run_length, lead_time_to_start = adjust_forecast_datetimes(
    available_date='2026-04-23 07:00+00:00',
    run_length_needed=3,
    lead_time_to_start_needed=3,
    model='gefs'
)

print(f'init_date: {init_date}')
print(f'run_length: {run_length}')
print(f'lead_time_to_start: {lead_time_to_start}')
```
 with output

 ```
init_date: 2026-04-23 00:00:00+00:00
run_length: 6
lead_time_to_start: 9
 ```
Those outputs could then be directly passed as inputs to {py:func}`hefty.solar.get_solar_forecast`. 

Model delays are more than just a fixed time: they can vary by lead time and by cycle time. And some cycles have different total run lengths and interval size for some models. {py:func}`hefty.utilities.adjust_forecast_datetimes` adjusts for all of this for you.

Delays calculated in {py:func}`adjust_forecast_datetimes<hefty.utilities.adjust_forecast_datetimes>` are based on experiments in this notebook [docs/forecast_model_delays.ipynb](https://github.com/williamhobbs/hefty/blob/main/docs/forecast_model_delays.ipynb) (or see this markdown version, [docs/forecast_model_delays.md](https://github.com/williamhobbs/hefty/blob/main/docs/forecast_model_delays.md)), documentation published by ECMWF, and this cool dashboard by dynamical.org, [https://dynamical.org/status/](https://dynamical.org/status/).

## Output timestamps

hefty defaults to hourly outputs with **center (midpoint) of interval timestamps** for outputs. This is done to ensure that solar position calculations are performed for times at the center of intervals. This is generally consistent with pvlib[^pvlib1][^pvlib2] and NREL (NLR) SAM[^sam1].

### References
[^sfa]: [https://forecastarbiter.epri.com/definitions/](https://forecastarbiter.epri.com/definitions/)
[^pvlib1]: [https://pvlib-python.readthedocs.io/en/v0.16.1/gallery/irradiance-transposition/plot_interval_transposition_error.html](https://pvlib-python.readthedocs.io/en/v0.16.1/gallery/irradiance-transposition/plot_interval_transposition_error.html)
[^pvlib2]: [https://pvlib-python.readthedocs.io/en/v0.16.1/user_guide/modeling_topics/weather_data.html](https://pvlib-python.readthedocs.io/en/v0.16.1/user_guide/modeling_topics/weather_data.html)
[^sam1]: [https://samrepo.nlr.gov/help/weather_time_convention.html](https://samrepo.nlr.gov/help/weather_time_convention.html)