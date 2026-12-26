import { describe, expect, it } from "vitest";
import { makeBall } from "../physics/ball";
import { makeTable } from "../physics/table";
import { type GameState } from "../game/state";
import { generateCandidates, pathClear, type Candidate, type CandidateKind } from "./candidates";
import { verificationPool, VERIFY_QUOTA, VERIFY_TOP_K, type EvaluatedCandidate } from "./agent";

const stripes = (balls: GameState["balls"]): GameState => ({
  balls,
  turn: 1,
  groups: { 0: "solids", 1: "stripes" },
  ballInHand: false,
  winner: null,
  broken: true,
  shotCount: 12,
});

describe("pathClear", () => {
  const table = makeTable();

  it("rejects a direct shot with a ball sitting on the object ball's line", () => {
    // 9 heads for the top-right pocket; a solid sits halfway along that line.
    const g = stripes([
      makeBall(0, 0.1, 0.1),
      makeBall(9, 0.5, 0.3),
      makeBall(1, 0.75, 0.4),
      makeBall(8, -0.9, -0.4),
    ]);
    const direct = generateCandidates(g, table).find(
      (c) => c.kind === "direct" && c.targetBall === 9 && c.pocketId === "tr",
    );
    expect(direct).toBeDefined();
    expect(pathClear(g, direct!)).toBe(false);
  });

  it("accepts the same shot once the blocker is moved off the line", () => {
    const g = stripes([
      makeBall(0, 0.1, 0.1),
      makeBall(9, 0.5, 0.3),
      makeBall(1, 0.75, -0.4),
      makeBall(8, -0.9, -0.4),
    ]);
    const direct = generateCandidates(g, table).find(
      (c) => c.kind === "direct" && c.targetBall === 9 && c.pocketId === "tr",
    );
    expect(pathClear(g, direct!)).toBe(true);
  });

  it("doesn't count a combo's own first ball as a blocker", () => {
    const g = stripes([
      makeBall(0, -0.3, 0),
      makeBall(10, 0.2, 0.1),
      makeBall(9, 0.5, 0.25),
      makeBall(8, -0.9, -0.4),
    ]);
    const combos = generateCandidates(g, table).filter((c) => c.kind === "combo");
    expect(combos.length).toBeGreaterThan(0);
    expect(combos.some((c) => pathClear(g, c))).toBe(true);
  });
});

// Hand-built ranked candidates: only kind and order matter to the pool.
const ranked = (kinds: CandidateKind[]): EvaluatedCandidate[] =>
  kinds.map((kind, i) => ({
    cand: { id: i, kind } as Candidate,
    features: [],
    prior: 1 - i / 100,
    orderScore: 1 - i / 100,
  }));

describe("verificationPool", () => {
  it("checks every kind of shot, not just the top-ranked kind", () => {
    // Banks dominate the ranking, as they do in real play.
    const all = ranked([
      ...Array<CandidateKind>(20).fill("bank"),
      ...Array<CandidateKind>(5).fill("kick"),
      ...Array<CandidateKind>(5).fill("combo"),
      ...Array<CandidateKind>(5).fill("direct"),
    ]);
    const pool = verificationPool(all);
    const count = (k: CandidateKind) => pool.filter((e) => e.cand.kind === k).length;
    expect(pool.length).toBe(VERIFY_TOP_K);
    for (const k of ["bank", "kick", "combo", "direct"] as const) {
      expect(count(k)).toBeGreaterThanOrEqual(VERIFY_QUOTA[k]);
    }
  });

  it("gives unused slots to the next best shots of any kind", () => {
    const all = ranked([...Array<CandidateKind>(20).fill("bank"), "direct"]);
    const pool = verificationPool(all);
    expect(pool.length).toBe(VERIFY_TOP_K);
    expect(pool.filter((e) => e.cand.kind === "direct").length).toBe(1);
  });

  it("keeps the ranking order", () => {
    const all = ranked(["bank", "kick", "bank", "combo", "direct", "bank"]);
    const pool = verificationPool(all);
    const scores = pool.map((e) => e.orderScore);
    expect(scores).toEqual([...scores].sort((a, b) => b - a));
  });
});
