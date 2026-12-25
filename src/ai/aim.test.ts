import { describe, expect, it } from "vitest";
import { makeBall } from "../physics/ball";
import { makeTable } from "../physics/table";
import { type GameState } from "../game/state";
import { takeShot } from "../game/game";
import { generateCandidates, type Candidate } from "./candidates";
import { shotSucceeded } from "./rollout";
import { refineAim } from "./aim";

// Ghost-ball and mirror aiming ignore collision-induced throw and the
// cushion's non-mirror rebound, so many geometrically perfect candidates miss
// in the real engine. refineAim corrects the aim with the engine itself. Each
// layout below was picked because the geometric aim misses there; the
// precondition asserts that, so the test can't pass vacuously.

const layout = (cue: [number, number], nine: [number, number]): GameState => ({
  balls: [makeBall(0, ...cue), makeBall(9, ...nine), makeBall(8, -0.9, -0.4)],
  turn: 1,
  groups: { 0: "solids", 1: "stripes" },
  ballInHand: false,
  winner: null,
  broken: true,
  shotCount: 12,
});

const firstMiss = (
  g: GameState,
  pick: (c: Candidate) => boolean,
): Candidate | undefined => {
  const table = makeTable();
  return generateCandidates(g, table)
    .filter(pick)
    .find((c) => !shotSucceeded(takeShot(g, table, c.action), c.targetBall));
};

describe("refineAim", () => {
  it("corrects a cut shot that throw pushes off the ghost-ball line", () => {
    const table = makeTable();
    const g = layout([0, -0.3], [0.7, 0.1]);
    const cand = firstMiss(g, (c) => c.kind === "direct" && c.pocketId === "tr");
    expect(cand, "precondition: the ghost-ball aim misses").toBeDefined();
    const action = refineAim(g, table, cand!);
    expect(shotSucceeded(takeShot(g, table, action), 9)).toBe(true);
  });

  it("corrects a one-rail bank that the mirror line misses", () => {
    const table = makeTable();
    const g = layout([-0.3, -0.2], [0.6, 0.2]);
    const cand = firstMiss(
      g,
      (c) => c.kind === "bank" && c.railsPlanned === 1 && c.pocketId === "tl",
    );
    expect(cand, "precondition: the mirror aim misses").toBeDefined();
    const action = refineAim(g, table, cand!);
    expect(shotSucceeded(takeShot(g, table, action), 9)).toBe(true);
  });

  it("only changes the aim angle, and only by a small correction", () => {
    const table = makeTable();
    const g = layout([0, -0.3], [0.7, 0.1]);
    const cand = firstMiss(g, (c) => c.kind === "direct" && c.pocketId === "tr")!;
    const action = refineAim(g, table, cand);
    expect(action.power).toBe(cand.action.power);
    expect(action.sideSpin).toBe(cand.action.sideSpin);
    expect(action.topSpin).toBe(cand.action.topSpin);
    expect(Math.abs(action.phi - cand.action.phi)).toBeLessThanOrEqual(0.12);
  });
});
