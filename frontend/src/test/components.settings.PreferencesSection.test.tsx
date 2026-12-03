import { fireEvent, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import PreferencesSection from "../components/settings/PreferencesSection";
import { loadVoiceEnabled } from "../lib/voice";
import { renderWithProviders } from "./renderWithProviders";

beforeEach(() => localStorage.clear());
afterEach(() => vi.unstubAllGlobals());

describe("PreferencesSection voice feedback", () => {
  it("disables the switch where the browser cannot speak", () => {
    renderWithProviders(<PreferencesSection />);
    const toggle = screen.getByRole("switch", { name: /voice feedback|語音回饋/i });
    expect(toggle).toBeDisabled();
    expect(toggle).toHaveAttribute("aria-checked", "false");
  });

  it("turns voice feedback off and on, silencing anything mid-sentence", () => {
    const synth = { speak: vi.fn(), cancel: vi.fn() };
    vi.stubGlobal("speechSynthesis", synth);
    vi.stubGlobal("SpeechSynthesisUtterance", class {});
    renderWithProviders(<PreferencesSection />);
    const toggle = screen.getByRole("switch", { name: /voice feedback|語音回饋/i });
    expect(toggle).toHaveAttribute("aria-checked", "true");

    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-checked", "false");
    expect(loadVoiceEnabled()).toBe(false);
    expect(synth.cancel).toHaveBeenCalledTimes(1);

    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-checked", "true");
    expect(loadVoiceEnabled()).toBe(true);
  });
});
