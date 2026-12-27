import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, test } from "vitest";

import en from "../../locales/en.json";
import hi from "../../locales/hi.json";
import ta from "../../locales/ta.json";
import { App } from "./App";

afterEach(cleanup);

test("shows the title and the research warning from the locale file", () => {
  render(<App />);

  expect(screen.getByRole("heading", { level: 1 }).textContent).toBe(en.app.title);
  expect(screen.getByRole("note").textContent).toBe(en.app.banner);
});

test.each([
  ["ta", ta],
  ["hi", hi],
])("%s has the same text keys as English", (_language, locale) => {
  expect(Object.keys(locale.app).sort()).toEqual(Object.keys(en.app).sort());
});
