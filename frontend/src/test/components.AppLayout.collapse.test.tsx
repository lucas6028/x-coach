import { afterEach, describe, expect, it, vi } from "vitest";
import { waitFor } from "@testing-library/react";
import { renderWithProviders } from "./renderWithProviders";
import AppLayout from "../components/AppLayout";

// The desktop rail is the only element sized 236px (open) or 76px (collapsed); the phone drawer's
// copy of the sidebar is a fixed 240px.
const collapsed = () => document.querySelector('[style*="width: 76px"]') !== null;
const open = () => document.querySelector('[style*="width: 236px"]') !== null;

function stubReducedMotion(reduce: boolean) {
  // setup.ts stubs rAF to never fire; this behaviour is the frame after mount, so run it for real.
  vi.stubGlobal("requestAnimationFrame", (cb: FrameRequestCallback) => setTimeout(() => cb(0), 0));
  vi.stubGlobal("cancelAnimationFrame", (id: number) => clearTimeout(id));
  vi.stubGlobal(
    "matchMedia",
    vi.fn((query: string) => ({
      matches: reduce && query.includes("prefers-reduced-motion"),
      media: query,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      addListener: vi.fn(),
      removeListener: vi.fn(),
    }))
  );
}

afterEach(() => vi.unstubAllGlobals());

describe("AppLayout — a page that asks for a collapsed rail", () => {
  it("mounts the rail open and then collapses it, so the width transition plays", async () => {
    stubReducedMotion(false);
    renderWithProviders(
      <AppLayout initialSidebarOpen={false}>
        <p>game</p>
      </AppLayout>
    );
    expect(open()).toBe(true);
    await waitFor(() => expect(collapsed()).toBe(true));
    expect(open()).toBe(false);
  });

  it("starts already collapsed when reduced motion is requested", () => {
    stubReducedMotion(true);
    renderWithProviders(
      <AppLayout initialSidebarOpen={false}>
        <p>game</p>
      </AppLayout>
    );
    expect(collapsed()).toBe(true);
  });

  it("leaves the rail open on pages that do not ask", async () => {
    stubReducedMotion(false);
    renderWithProviders(
      <AppLayout>
        <p>page</p>
      </AppLayout>
    );
    await new Promise((r) => setTimeout(r, 50));
    expect(open()).toBe(true);
    expect(collapsed()).toBe(false);
  });
});
