import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    include: ["src/**/*.test.ts"],
    environment: "node",
    // Five tests play a whole AI turn, thousands of simulated shots. The
    // slowest takes about 5 s on a laptop and took 12.5 s on a GitHub runner,
    // so the default 5 s limit fails correct code. This is the budget for a
    // hung test, not a target.
    testTimeout: 60_000,
  },
});
