import { describe, expect, it } from "vitest";
import type { CellResult } from "./api";
import { agreement, bands, colour, gradeLabel, worst } from "./score";

const cell = (probability: number, index = 0): CellResult => ({
  index,
  row: 0,
  col: index,
  box: [0, 0, 1, 1],
  probability,
  defect_chance: probability,
  grades: [1 - probability, 0, 0, probability],
  grade: probability >= 0.5 ? "1" : "0",
  flagged: probability >= 0.5,
});

describe("colour", () => {
  it("runs from green through amber to red", () => {
    expect(colour(0)).toBe("rgb(52, 211, 153)");
    expect(colour(0.5)).toBe("rgb(251, 191, 36)");
    expect(colour(1)).toBe("rgb(239, 68, 68)");
    expect(colour(7)).toBe(colour(1));
  });
});

describe("agreement with the experts", () => {
  it("counts caught, missed and false alarms at a threshold", () => {
    const cells = [cell(0.9, 0), cell(0.8, 1), cell(0.2, 2), cell(0.6, 3)];
    const labels = [1, 0.6667, 1, 0];
    expect(agreement(cells, labels, 0.5)).toEqual({ defective: 3, flagged: 3, caught: 2, falseAlarms: 1, missed: 1 });
    expect(agreement(cells, labels, 0.85)).toEqual({ defective: 3, flagged: 1, caught: 1, falseAlarms: 0, missed: 2 });
    expect(agreement(cells, null, 0.5)).toBeNull();
    expect(agreement(cells, [1], 0.5)).toBeNull();
  });
});

describe("summaries", () => {
  it("ranks and bands cells", () => {
    const cells = [cell(0.1, 0), cell(0.95, 1), cell(0.3, 2), cell(0.6, 3), cell(0.8, 4)];
    expect(worst(cells, 2).map((c) => c.index)).toEqual([1, 4]);
    expect(bands(cells)).toEqual([1, 1, 1, 2]);
  });

  it("names the expert grades", () => {
    expect(gradeLabel(0.6666666)).toBe("2/3");
    expect(gradeLabel(1)).toBe("1, defective");
    expect(gradeLabel(null)).toBe("not graded");
  });
});
