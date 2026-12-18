(time_related_features_of_NWP_outputs)=
# Time-related features of weather model outputs
_[April 2026 notes that led to `get_fcast_definition` and `adjust_forecast_datetimes`]_\
_[Also see the page on [Calculating Forecast Model Delays](forecast_model_delays)]_


- Weather forecast models, like NOAA NCEP's GFS and HRRR and ECMWF's IFS:
  1. **do** get run at a certain frequency (e.g., initialized every 6 hours). These run times are sometimes referred to as _cycle times_ when thinking in terms of hour of the day (e.g., 06Z) and _initialization time_ (or date, or datetime) when thinking of the complete datetime (e.g., `2026-04-14 06:00+00:00`)
  2. **_can_** have varying forecast run lengths (e.g., for ECMWF IFS, the 00Z and 12Z runs go out 360h from the initialization time, while the 06Z and 18Z runs only go out 144h)
  3. **_can_** have forecast time steps that vary with _lead time_ (e.g. also for IFS, hours 0 to 144 are in 3h steps, hours 150 to 360 have 6h steps)
  4. **do** have delays between the initialization time and the time when forecast outputs first become available (e.g., for NOAA GFS, 238 min, or 03:58Z for a 00Z initialization time)
  5. **_can_** have additional time delay for each additional forecasted interval's outputs to become available (e.g., also for GFS, about 16 seconds for each forecasted hour)
  6.  **_can_** have initial delays (#4) and additional per-hour delays (#5) that vary with cycle time and/or lead time

_And it's worth noting that most of these features (#2-6, particularly #3-6) can vary over time. For example, ECMWF increased IFS run lengths (#2) on 2024-11-12 and reduced delays sometime in October 2025._ 

## The problem
Regular users of forecasts may not care about these nuances. Rather than caring about initialization time, they are usually interested in something like _available time_. And if they want to know the forecast for a specific 3-hour window, they just want whatever forecast intervals cover that window, even if they start before and/or end after the window. 

For example, if it's 10 AM UTC and a user wants to know the forecast for the next 20 hours, they don't want to figure out if the 06Z cycle time outputs are available yet or if they need to look for the older 00Z outputs. They also don't want to figure out if they need to look for forecast outputs in one-hour steps from 0 to 20, or 3-hour steps from 0 to 21.

In that example, a sort of "trial-and-error" approach could work to simply find the latest outputs that cover at least 6 AM UTC the following day. This is reasonable for real-time/operational forecasts, but may not work for studies related to forecasts. 

As a new example, assume a user wants to explore errors in forecasts that are available by 10 AM UTC every day and cover 12 PM that day through the following 24 hours, and they need to download a 1 year history of these forecasts. Choosing the cycle time and list of valid times/lead times for each forecast can become non-trivial, especially if the user wants to switch between models, vary lead times, etc.

## Proposed solution
A function that takes in:
- the forecast model of interest, e.g., GEFS 
- an available time, e.g., `2026-04-14 10:00+00:00`
- a lead time to the start of the forecast (e.g., 2 hours if the first interval is to be for `2026-04-14 12:00+00:00`)
- a run length (e.g., 24 hours) from the lead time to the end of the forecast

And the function returns:
- the most recent initialization datetime for which the users requested forecast range, `2026-04-14 10:00+00:00` to `2026-04-15 10:00+00:00`, would have been available. For example, it might be `2026-04-14 06:00+00:00`.
- a list of forecast intervals that match the intervals available from the initialization datetime and includes all the hours in the requested range, e.g., `[3, 6, 9, 12, 15, 18, 21, 24, 27, 30]` (*note, for this example, the valid times would range from `2026-04-14 09:00+00:00` to `2026-04-15 11:00+00:00` to provide full coverage of the window of interest for the user with the 3-hour time step of GEFS*).

The function should also:
- Check to see if the input available time is timezone-aware. UTC could be assumed if it is not tz-aware, but the user should be warned about this.
- Provide a helpful error if the user requests forecasts that are not available for the given model, available time, and total forecast length

_NOT INCLUDED (for now): "stitching" together different forecast runs could be useful. For example, if a user wants a 40-hour forecast from the HRRR, get the first ~18 hours from the most recent 18h cycle run and the remaining hours from the most recent 48h cycle run._

## One challenge
One challenge is having a clear, clean way to define parameters (features #1-6 above) for each model...

## Possible solution
The primary challenge is calculating a solution with all of these constraints. Maybe a simple iterative approach it best: 
1. start with the most recent cycle at or before the requested available time
   - could use the pandas `floor` function with `hours=update_frequency` for the chosen model, but what if there is not a fixed frequency? use 
3. calculate max forecast length needed given that initialization time
4. calculate the total delay that would occur for that cycle time and forecast length
5. if that delay is less than the difference between the available time and the initialization time, use that initialization time. If not, move to the next cycle time, and repeat steps 2-4. 
6. Put a cap on the number of loops/iterations (put steps 1-4 in a while loop?). Cap should be something like the number of hours between the longest run times for a given model plus the max possible delay for the model (e.g., 6 hours plus 2 hours for HRRR, since it has 48h runs every 6 hours and output can be delayed up to 2 hours [1, 2], or 12 plus 9 hours for IFS Single, because the longer "oper" runs are every 12 hours and output used to be delayed by about 9 hour, although it looks like about 7.5 hours since 2025 Oct.)

### Assumptions:
- Forecast cycles operate such that outputs for a given valid time show up in logical sequential order. For example, outputs valid for 12z will be available from the 00z cycle _before_ they are available from the 06z cycle.
- Forecast cycles are no more often than once per hours and are at the top of the hour
- The "best" cycle will be within the greater of 24 hours or the maximum delay to get out all forecast hours for all variations of a model's schedule, plus the number of hours to the most recent cycle.
  - For example, if a model takes as most 12 hours to produce all outputs for any cycle and the most recent cycle was 3 hours ago, search for the best cycle within the last `max(24, 12) + 3 = 27` hours. If there was a model that took more than 24 hours to complete, e.g., 36 hours, it would be `max(24, 36) + 3 = 36` hours.

[1] [https://dynamical.org/status/](https://dynamical.org/status/), see "more details" for NOAA HRRR 48h AWS.\
[2] [https://gist.github.com/williamhobbs/9585ff5d1248ab5de4d9e8665d7c8ea6](https://gist.github.com/williamhobbs/9585ff5d1248ab5de4d9e8665d7c8ea6)
