"""Print one Block Lab canvas as PNG; only the local dev origin is used."""
import sys
from playwright.sync_api import sync_playwright

with sync_playwright() as engine:
    browser = engine.chromium.launch(args=['--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
    try:
        page = browser.new_page(viewport={'width': 768, 'height': 768}, device_scale_factor=1)
        page.set_default_timeout(18000)
        page.goto('http://127.0.0.1:8136' + sys.argv[1], wait_until='domcontentloaded')
        page.locator('#notice[hidden]').wait_for(state='attached')
        png = page.locator('canvas').screenshot(type='png')
        assert png[16:24] == (768).to_bytes(4, 'big') * 2, 'Unexpected canvas dimensions'
        sys.stdout.buffer.write(png)
    finally:
        browser.close()
