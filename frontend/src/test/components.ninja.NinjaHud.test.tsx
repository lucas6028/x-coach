import { describe, it, expect, vi } from "vitest";
import { screen, fireEvent } from "@testing-library/react";
import { renderWithProviders } from "./renderWithProviders";
import NinjaHud from "../components/ninja/NinjaHud";

describe("NinjaHud", () => {
  it("shows the score and lives", () => {
    renderWithProviders(<NinjaHud score={1500} combo={0} lives={2} pop={0} bombFlash={false} />);
    expect(screen.getByText("1,500")).toBeInTheDocument();
    // 2 of 5 hearts filled.
    expect(screen.getByText("❤️❤️🖤🖤🖤")).toBeInTheDocument();
  });

  it("shows the combo pop from 3", () => {
    renderWithProviders(<NinjaHud score={0} combo={5} lives={3} pop={4} bombFlash={false} />);
    expect(screen.getByText("5 combo!")).toBeInTheDocument();
  });

  it("hides the combo pop below 3", () => {
    renderWithProviders(<NinjaHud score={0} combo={2} lives={3} pop={0} bombFlash={false} />);
    expect(screen.queryByText(/combo!/)).not.toBeInTheDocument();
  });

  it("says a fruit was dropped only while the miss flash is on", () => {
    const { unmount } = renderWithProviders(
      <NinjaHud score={0} combo={0} lives={2} pop={0} bombFlash={false} missFlash />
    );
    expect(screen.getByText("Fruit dropped!")).toBeInTheDocument();
    unmount();
    renderWithProviders(<NinjaHud score={0} combo={0} lives={2} pop={0} bombFlash={false} />);
    expect(screen.queryByText("Fruit dropped!")).not.toBeInTheDocument();
  });

  it("offers a sound switch only when given a handler, labelled by what it will do", () => {
    const onToggleMute = vi.fn();
    const { unmount } = renderWithProviders(
      <NinjaHud score={0} combo={0} lives={3} pop={0} bombFlash={false} onToggleMute={onToggleMute} />
    );
    fireEvent.click(screen.getByRole("button", { name: "Mute sound effects" }));
    expect(onToggleMute).toHaveBeenCalledOnce();
    unmount();
    renderWithProviders(
      <NinjaHud score={0} combo={0} lives={3} pop={0} bombFlash={false} muted onToggleMute={onToggleMute} />
    );
    expect(screen.getByRole("button", { name: "Turn sound effects on" })).toBeInTheDocument();
  });

  it("has no sound switch without a handler", () => {
    renderWithProviders(<NinjaHud score={0} combo={0} lives={3} pop={0} bombFlash={false} />);
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });

  it("shows the bomb banner over the combo", () => {
    renderWithProviders(<NinjaHud score={0} combo={5} lives={0} pop={4} bombFlash />);
    expect(screen.getByText("💥 BOOM")).toBeInTheDocument();
    expect(screen.queryByText("5 combo!")).not.toBeInTheDocument();
  });
});
