(troubleshooting)=
# Troubleshooting

## GRIB file issues
GRIB files can occasionally download with missing/incomplete artifacts. This has been known to cause errors like:

```
TypeError: objects must be an iterable containing only DataTree(s), Dataset(s), DataArray(s), and dictionaries: ['t2m']
```

If forecasts contain unexpected missing/incomplete values, try deleting cached GRIB files from your
Herbie cache. See the Herbie cache configuration docs:
[https://herbie.readthedocs.io/en/stable/user_guide/configure.html](https://herbie.readthedocs.io/en/stable/user_guide/configure.html). Navigating to the corresponding `~\data` folder, e.g., `C:\Users\[username]\data\ifs\20240605`, and deleting the contents may fix this.

If deleting the cache does not resolve the issue, try downloading the same
forecast from a different Herbie source, such as Azure, Google, or AWS.


## Server issues
ECMWF IFS/AIFS data have known issues via AWS that can result in 503 SlowDown responses. See [https://forum.ecmwf.int/t/503-slowdown-errors-for-requests-to-s3-ecmwf-forecasts/14345](https://forum.ecmwf.int/t/503-slowdown-errors-for-requests-to-s3-ecmwf-forecasts/14345), [https://github.com/blaylockbk/Herbie/discussions/487](https://forum.ecmwf.int/t/503-slowdown-errors-for-requests-to-s3-ecmwf-forecasts/14345). Using `priority='google'` (or `'azure'`) will likely help. 

Conversely, AWS may be more reliable than Google or Azure for NOAA models. 

## Install issues, Python version

If you have problems installing dependencies or get errors related to `eccodes` (e.g., `RuntimeError: Cannot find the ecCodes library`), one possibility is that you are using a version of Python that is not yet fully supported by some dependencies. Among other possibilities, ECMWF appears to sometimes get behind in publishing wheels for all platforms. If you are using one of the latest versions of Python, downgrading to an earlier version that is till in "bugfix" status, or even "security", may fix these issues. 

## Firewall/certificate issues
If you are using `hefty` behind a firewall, you might run into SSL/certificate issues. Making sure that Python knows where to find valid local certificates might help. _Potential_ solutions include the following, but check with your IT/security resources first:

**Option 1**: Install `pip-system-certs`:

```bash
pip install pip_system_certs
```

**Option 2**: Use `certifi` and set environment variables at the beginning of each script/notebook:

```python 
import certifi
# Set requests to use the certificates in your current environment
os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()
os.environ['CURL_CA_BUNDLE'] = certifi.where()
```

## Intermittent SSL errors

In some instances, intermittent SSL errors (`Exception has occured : Processing failed:`... `[SSL: UNEXPECTED_EOF_WHILE_READING]` ...) _might_ be fixed by upgrading urllib3, e.g., `pip install --upgrade urllib3`.