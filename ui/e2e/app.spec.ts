import { expect, test } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
import { readFileSync } from "node:fs";

const JPEG = readFileSync(new URL("./tiny.jpg", import.meta.url));

test("upload, sample, model, keyboard, theme, batch export", async ({ page }) => {
  const hosts = new Set<string>();
  page.on("request", (request) => {
    const url = request.url();
    if (url.startsWith("http://") || url.startsWith("https://")) hosts.add(new URL(url).host);
  });
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "DINO-MAC Detector" })).toBeVisible();
  await page.getByLabel("Choose an image file").setInputFiles({ name: "tiny.jpg", mimeType: "image/jpeg", buffer: JPEG });
  await expect(page.locator(".zone").first()).toBeVisible({ timeout: 30000 });
  await page.evaluate(async (bytes: number[]) => {
    const file = new File([new Uint8Array(bytes)], "pasted.jpg", { type: "image/jpeg" });
    const data = new DataTransfer();
    data.items.add(file);
    window.dispatchEvent(new ClipboardEvent("paste", { bubbles: true, clipboardData: data }));
  }, [...JPEG]);
  await expect(page.getByText("pasted.jpg")).toBeVisible({ timeout: 30000 });
  await page.getByRole("button", { name: "F2 MAC" }).click();
  await page.getByRole("button", { name: "Try sample 1" }).click();
  await expect(page.getByText(/Known label for this sample/)).toBeVisible();
  await page.getByRole("tab", { name: "Detect" }).focus();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("tab", { name: "Batch" })).toHaveAttribute("aria-selected", "true");
  await page.getByRole("tab", { name: "Batch" }).focus();
  await page.locator("#panel-batch input[type=file]").setInputFiles({ name: "batch.jpg", mimeType: "image/jpeg", buffer: JPEG });
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export CSV" }).click();
  const file = await download;
  expect(file.suggestedFilename()).toBe("batch.csv");
  const before = await page.locator("html").getAttribute("data-theme");
  await page.getByRole("button", { name: "Toggle color theme" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", before === "dark" ? "light" : "dark");
  for (const host of hosts) {
    expect(host.startsWith("127.0.0.1"), host).toBeTruthy();
  }
});

test("axe has no serious or critical violations", async ({ page }) => {
  await page.goto("/");
  const results = await new AxeBuilder({ page }).analyze();
  const bad = results.violations.filter((item) => item.impact === "serious" || item.impact === "critical");
  expect(bad, JSON.stringify(bad, null, 2)).toEqual([]);
});

test("screenshots at three widths in both themes", async ({ page }) => {
  await page.goto("/#gallery");
  for (const theme of ["light", "dark"] as const) {
    await page.evaluate((value) => {
      document.documentElement.dataset.theme = value;
      localStorage.setItem("dinomac-theme", value);
    }, theme);
    await page.reload();
    await page.goto("/#gallery");
    for (const width of [360, 768, 1280]) {
      await page.setViewportSize({ width, height: 900 });
      await page.screenshot({ path: `screenshots/${theme}-${width}.png`, fullPage: true });
    }
  }
});
