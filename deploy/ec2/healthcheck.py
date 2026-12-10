"""Docker health check: require all M2-F model components to be ready."""
from urllib.error import URLError
from urllib.request import urlopen


try:
    with urlopen("http://127.0.0.1:8000/ready", timeout=4) as response:
        if response.status != 200:
            raise SystemExit(1)
except (OSError, URLError):
    raise SystemExit(1)
