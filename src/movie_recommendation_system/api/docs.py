"""API reference page rendered with Stoplight Elements."""

from fastapi.responses import HTMLResponse

ELEMENTS_VERSION = "9.0.30"
_CDN = f"https://unpkg.com/@stoplight/elements@{ELEMENTS_VERSION}"
# Subresource integrity pins the exact files, so a compromised CDN can't swap them.
_JS_SRI = "sha384-cUNgzzIq03hUQLuTMVBz8PsfjA7cwqO8gk+69PetkMuIIgt3N/ecXzm+ee34bsgK"
_CSS_SRI = "sha384-iVQBHadsD+eV0M5+ubRCEVXrXEBj+BqcuwjUwPoVJc0Pb1fmrhYSAhL+BFProHdV"


def stoplight_elements_html(openapi_url: str, title: str) -> HTMLResponse:
    return HTMLResponse(f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1, shrink-to-fit=no">
    <title>{title}</title>
    <script src="{_CDN}/web-components.min.js" integrity="{_JS_SRI}" crossorigin="anonymous"></script>
    <link rel="stylesheet" href="{_CDN}/styles.min.css" integrity="{_CSS_SRI}" crossorigin="anonymous">
    <style>html, body {{ height: 100%; margin: 0; }}</style>
  </head>
  <body>
    <elements-api apiDescriptionUrl="{openapi_url}" router="hash" layout="sidebar" tryItCredentialsPolicy="same-origin"></elements-api>
  </body>
</html>""")
