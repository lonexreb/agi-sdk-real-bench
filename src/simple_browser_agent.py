from patchright.sync_api import sync_playwright


QUERY = "what is the most famous food in San Francisco"


def run():
    with sync_playwright() as p:
        # Launch browser (set headless=True if you don't want to see the window)
        browser = p.chromium.launch(headless=False)
        page = browser.new_page()

        # 1. Go to Google
        page.goto("https://www.google.com", wait_until="domcontentloaded")

        # (Optional) If a cookie banner appears in your region, you may need to dismiss it.
        # This is very region/locale dependent, so you might comment it out if it fails.
        try:
            page.locator("button:has-text('Accept all')").click(timeout=2000)
        except Exception:
            pass  # Ignore if the banner isn't there

        # 2. Find the search bar and click it
        # Google usually uses `textarea[name="q"]` for the main search box
        search_box = page.locator('textarea[name="q"]')
        search_box.click()

        # 3. Type the query
        search_box.fill(QUERY)

        # 4. Press Enter to search
        page.keyboard.press("Enter")

        # Wait for results page to load
        page.wait_for_load_state("networkidle")

        # 5. Click the first result
        # A simple selector: first <h3> inside a link in the results
        first_result = page.locator("a h3").first
        first_result.click()

        # Wait for the target page to load
        page.wait_for_load_state("networkidle")

        # 6. Retrieve the first paragraph
        first_paragraph = None
        try:
            first_paragraph = page.locator("p").first.inner_text()
        except Exception:
            first_paragraph = "[Could not find a paragraph on the page]"

        # 7. Print to console
        print("\n=== FIRST PARAGRAPH FROM FIRST RESULT ===\n")
        print(first_paragraph)
        print("\n=========================================\n")

        browser.close()


if __name__ == "__main__":
    run()
