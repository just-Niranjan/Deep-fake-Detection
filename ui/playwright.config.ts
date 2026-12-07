import { defineConfig, devices } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  timeout: 120000,
  use: { ...devices["Desktop Chrome"], baseURL: "http://127.0.0.1:8765" },
  webServer: {
    command: ".\\.venv\\Scripts\\python.exe -m app.main --port 8765",
    cwd: "..",
    url: "http://127.0.0.1:8765/api/health",
    timeout: 180000,
    reuseExistingServer: true,
  },
});
