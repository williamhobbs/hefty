.. currentmodule:: hefty

PV Model
---------


:py:func:`hefty.pv_model.model_pv_power` can take a portion of the resource
data DataFrame that is returned from :py:mod:`hefty.solar` functions, along
with plant specifications, and return modeled AC power and a modified version of the
resource dataframe. 

    \Note: hefty functions that return resource forecasts, like
    :py:func:`hefty.solar.get_solar_forecast`
    of :py:func:`hefty.solar.get_solar_forecast_ensemble`, include extra 
    columns, ``point`` and (for ensembles) ``member`` that correspond to the
    location and ensemble member. See :ref:`example_notebooks` in the
    the :doc:`../user_guide/index` for examples of iterating through
    the unique forecast combinations. 

This module comes from [1]_, with functions from [2]_. Additional
documentation is available in those references.

.. rubric:: References
.. [1] https://github.com/williamhobbs/pv-system-model
.. [2] Hobbs, W., Anderson, K., Mikofski, M., and Ghiz, M. "An approach to
   modeling linear and non-linear self-shading losses with pvlib." 2024 PV
   Performance Modeling Collaborative (PVPMC). 
   https://github.com/williamhobbs/2024_pvpmc_self_shade


.. automodule:: hefty.pv_model


    .. rubric:: Functions

    .. autosummary::
        :toctree: generated/
        
            model_pv_power
            